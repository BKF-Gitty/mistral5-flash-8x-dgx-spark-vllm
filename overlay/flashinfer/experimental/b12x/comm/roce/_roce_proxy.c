// RDMA proxy for the b12x RoCE one-shot all-reduce.
//
// One rank owns one pinned host region laid out as:
//
//   recv[src][slot]  (world * SLOTS * slot_bytes)  filled by peers' RDMA writes
//   flag[src][slot][rail] arrival word written on each rail after that rail's
//                         payload stripe
//   send[slot]       (SLOTS * slot_bytes)          staged by the local GPU kernel
//   ctrl             (FLAG_STRIDE)                 u32 seq, nbytes, error_latch,
//                                                  missing_peer, descriptor[2],
//                                                  missing_rail, failed_seq
//
// The GPU kernel stages its input into send[seq & 1], publishes nbytes and seq
// in ctrl, then spins on flag[peer][seq & 1][rail] for every peer and rail.  The
// proxy thread
// below spins on ctrl.seq and, for every peer, stripes the payload across every
// rail.  A rail is one (local HCA, peer HCA) link chosen per peer at connect time:
// on a switched fabric rail h is HCA h on both ends; on a switchless ring each
// peer is reached through the HCAs cabled to it.  Each stripe is followed by its own 4-byte arrival
// write on the same reliable QP, so its flag cannot become visible before its payload.  The GPU
// waits for every stripe flag before consuming the receive slot.  Nothing on the receive path
// involves the host.
//
// This file is compiled by b12x.comm.roce._proxy at first use with the host
// gcc and libibverbs; it must stay plain C with no CUDA dependency.

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define ROCE_MAX_PEERS 16
#define ROCE_MAX_HCAS 4
#define ROCE_MAX_RAILS 2
#define ROCE_SLOTS 2
#define ROCE_FLAG_STRIDE 128
#define ROCE_PORT 1
#define ROCE_SEND_DEPTH 256
#define ROCE_ABI_VERSION 5
// Model graphs leave sub-millisecond gaps between collectives.  Keep the
// proxy hot across those gaps; sleeping there adds one scheduler wakeup to
// every collective on the graph's critical path.
#define ROCE_IDLE_SPINS 20000000

typedef struct {
  uint64_t region_addr;
  uint32_t rkey[ROCE_MAX_HCAS];
  uint16_t lid[ROCE_MAX_HCAS];
  uint8_t gid[ROCE_MAX_HCAS][16];
  uint32_t mtu[ROCE_MAX_HCAS];
  uint32_t qp_num[ROCE_MAX_HCAS][ROCE_MAX_PEERS];
} roce_blob_t;

typedef struct {
  struct ibv_context* ctx;
  struct ibv_pd* pd;
  struct ibv_mr* mr;
  struct ibv_cq* cq;
  struct ibv_qp* qp[ROCE_MAX_PEERS];
  uint32_t outstanding[ROCE_MAX_PEERS];
  uint32_t total_outstanding;
  uint64_t writes_completed;
  uint64_t bytes_posted;
  union ibv_gid gid;
  uint16_t lid;
  enum ibv_mtu mtu;
} roce_hca_t;

typedef struct {
  int world;
  int rank;
  int n_hca;
  int n_rail;
  int gid_index;
  int traffic_class;
  roce_hca_t hca[ROCE_MAX_HCAS];
  uint8_t* region;
  size_t region_bytes;
  size_t slot_bytes;
  size_t recv_off;
  size_t flag_off;
  size_t send_off;
  size_t ctrl_off;
  int started;
  int rotate_peers;
  int proxy_tune;
  int proxy_pin_cpu;
  int proxy_rt;
  atomic_int proxy_rt_status;
  atomic_int proxy_tid;
  uint64_t peer_addr[ROCE_MAX_PEERS];
  // Per peer and rail: the local HCA that carries it and the peer's rkey on the
  // remote HCA at the other end of that link.
  int rail_hca[ROCE_MAX_PEERS][ROCE_MAX_RAILS];
  uint32_t peer_rkey[ROCE_MAX_RAILS][ROCE_MAX_PEERS];
  // Pre-initialized WR templates for proxy_tune=1 fast path.
  struct ibv_send_wr tmpl_data_wr[ROCE_MAX_PEERS][ROCE_MAX_RAILS];
  struct ibv_send_wr tmpl_flag_wr[ROCE_MAX_PEERS][ROCE_MAX_RAILS];
  pthread_t thread;
  atomic_int running;
  atomic_int failed;
  uint32_t last_seq;
  uint64_t ops_posted;
  uint64_t scatter_ops_posted;
  uint64_t writes_completed;
  char err[512];
} roce_ctx_t;

void roce_destroy(roce_ctx_t* c);

static void set_err(roce_ctx_t* c, const char* what, int e) {
  snprintf(c->err, sizeof(c->err), "%s: %s", what, e ? strerror(e) : "failed");
}

int roce_abi_version(void) { return ROCE_ABI_VERSION; }

int roce_layout(int world, uint64_t slot_bytes, uint64_t* out) {
  // out = {recv_off, flag_off, send_off, ctrl_off, total_bytes, flag_stride, slots}
  if (world < 2 || world > ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes % 4096) != 0) {
    return -1;
  }
  // Reject a layout whose arithmetic would wrap; the caller sizes slots from
  // configuration, so a wrapped region must fail here rather than at the NIC.
  uint64_t recv_bytes, flag_bytes, send_bytes, send_off, ctrl_off, total;
  if (slot_bytes > ((uint64_t)1 << 40) ||
      __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS, slot_bytes, &recv_bytes) ||
      __builtin_mul_overflow((uint64_t)world * ROCE_SLOTS * ROCE_MAX_RAILS,
                             (uint64_t)ROCE_FLAG_STRIDE, &flag_bytes) ||
      __builtin_mul_overflow((uint64_t)ROCE_SLOTS, slot_bytes, &send_bytes) ||
      __builtin_add_overflow(recv_bytes, flag_bytes, &send_off) ||
      __builtin_add_overflow(send_off, send_bytes, &ctrl_off) ||
      __builtin_add_overflow(ctrl_off, (uint64_t)ROCE_FLAG_STRIDE, &total)) {
    return -1;
  }
  uint64_t recv_off = 0;
  uint64_t flag_off = recv_off + recv_bytes;
  out[0] = recv_off;
  out[1] = flag_off;
  out[2] = send_off;
  out[3] = ctrl_off;
  out[4] = total;
  out[5] = ROCE_FLAG_STRIDE;
  out[6] = ROCE_SLOTS;
  return 0;
}

uint64_t roce_blob_bytes(void) { return sizeof(roce_blob_t); }

static int open_hca(roce_ctx_t* c, int h, const char* name) {
  int num = 0;
  struct ibv_device** list = ibv_get_device_list(&num);
  if (list == NULL) {
    set_err(c, "ibv_get_device_list", errno);
    return -1;
  }
  struct ibv_device* dev = NULL;
  for (int i = 0; i < num; i++) {
    if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
      dev = list[i];
      break;
    }
  }
  if (dev == NULL) {
    ibv_free_device_list(list);
    snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
    return -1;
  }
  roce_hca_t* hca = &c->hca[h];
  hca->ctx = ibv_open_device(dev);
  ibv_free_device_list(list);
  if (hca->ctx == NULL) {
    set_err(c, "ibv_open_device", errno);
    return -1;
  }
  struct ibv_port_attr port;
  if (ibv_query_port(hca->ctx, ROCE_PORT, &port) != 0) {
    set_err(c, "ibv_query_port", errno);
    return -1;
  }
  if (port.state != IBV_PORT_ACTIVE) {
    snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, ROCE_PORT);
    return -1;
  }
  hca->lid = port.lid;
  hca->mtu = port.active_mtu;
  if (ibv_query_gid(hca->ctx, ROCE_PORT, c->gid_index, &hca->gid) != 0) {
    set_err(c, "ibv_query_gid", errno);
    return -1;
  }
  hca->pd = ibv_alloc_pd(hca->ctx);
  if (hca->pd == NULL) {
    set_err(c, "ibv_alloc_pd", errno);
    return -1;
  }
  hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (hca->mr == NULL) {
    set_err(c, "ibv_reg_mr(pinned region)", errno);
    return -1;
  }
  hca->cq = ibv_create_cq(hca->ctx, ROCE_SEND_DEPTH * ROCE_MAX_PEERS, NULL, NULL, 0);
  if (hca->cq == NULL) {
    set_err(c, "ibv_create_cq", errno);
    return -1;
  }
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank) {
      continue;
    }
    struct ibv_qp_init_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.send_cq = hca->cq;
    attr.recv_cq = hca->cq;
    attr.qp_type = IBV_QPT_RC;
    attr.cap.max_send_wr = ROCE_SEND_DEPTH;
    attr.cap.max_recv_wr = 1;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    attr.cap.max_inline_data = 16;
    hca->qp[p] = ibv_create_qp(hca->pd, &attr);
    if (hca->qp[p] == NULL) {
      set_err(c, "ibv_create_qp", errno);
      return -1;
    }
    struct ibv_qp_attr init;
    memset(&init, 0, sizeof(init));
    init.qp_state = IBV_QPS_INIT;
    init.pkey_index = 0;
    init.port_num = ROCE_PORT;
    init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    int rc = ibv_modify_qp(hca->qp[p], &init,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
      set_err(c, "ibv_modify_qp(INIT)", rc);
      return -1;
    }
  }
  return 0;
}

static int env_truthy(const char* name) {
  const char* v = getenv(name);
  if (v == NULL || v[0] == '\0') {
    return 0;
  }
  if (strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "no") == 0 ||
      strcasecmp(v, "off") == 0) {
    return 0;
  }
  return 1;
}

static int pick_proxy_big_cpu(void) {
  const char* raw = getenv("B12X_ROCE_PROXY_CPU");
  if (raw != NULL && raw[0] != '\0' && strcasecmp(raw, "auto") != 0) {
    char* end = NULL;
    long v = strtol(raw, &end, 10);
    if (end != raw && v >= 0 && v < CPU_SETSIZE) {
      return (int)v;
    }
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
    return -1;
  }
  int best_cpu = -1;
  long best_freq = -1;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
    if (!CPU_ISSET(cpu, &mask)) {
      continue;
    }
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    long freq = 0;
    FILE* f = fopen(path, "r");
    if (f != NULL) {
      if (fscanf(f, "%ld", &freq) != 1) {
        freq = 0;
      }
      fclose(f);
    }
    // Prefer highest max-freq core (e.g., Cortex-X925 @ 3900 MHz on GB10),
    // breaking ties toward highest CPU ID (away from IRQ / main-thread CPU 0).
    if (freq > best_freq || (freq == best_freq && cpu > best_cpu)) {
      best_freq = freq;
      best_cpu = cpu;
    }
  }
  return best_cpu;
}

roce_ctx_t* roce_create(int world, int rank, const char* const* hca_names, int n_hca, int gid_index,
                        int traffic_class, void* region, uint64_t region_bytes, uint64_t slot_bytes,
                        char* err, uint64_t err_len) {
  uint64_t layout[7];
  if (roce_layout(world, slot_bytes, layout) != 0 || layout[4] > region_bytes || rank < 0 ||
      rank >= world || n_hca < 1 || n_hca > ROCE_MAX_HCAS || traffic_class < 0 ||
      traffic_class > 255) {
    snprintf(err, err_len, "invalid roce runtime geometry");
    return NULL;
  }
  roce_ctx_t* c = calloc(1, sizeof(*c));
  if (c == NULL) {
    snprintf(err, err_len, "out of memory");
    return NULL;
  }
  c->world = world;
  c->rank = rank;
  c->n_hca = n_hca;
  c->gid_index = gid_index;
  c->traffic_class = traffic_class;
  c->region = region;
  c->region_bytes = region_bytes;
  c->slot_bytes = slot_bytes;
  c->recv_off = layout[0];
  c->flag_off = layout[1];
  c->send_off = layout[2];
  c->ctrl_off = layout[3];
  c->rotate_peers = env_truthy("B12X_ROCE_ROTATE_PEERS");
  c->proxy_tune = env_truthy("B12X_ROCE_PROXY_TUNE");
  c->proxy_rt = env_truthy("B12X_ROCE_PROXY_RT");
  c->proxy_pin_cpu = (c->proxy_tune || getenv("B12X_ROCE_PROXY_CPU") != NULL)
                         ? pick_proxy_big_cpu()
                         : -1;
  for (int h = 0; h < n_hca; h++) {
    if (open_hca(c, h, hca_names[h]) != 0) {
      snprintf(err, err_len, "%s", c->err);
      roce_destroy(c);
      return NULL;
    }
  }
  return c;
}

int roce_local_blob(roce_ctx_t* c, void* out, uint64_t out_len) {
  if (out_len < sizeof(roce_blob_t)) {
    return -1;
  }
  roce_blob_t blob;
  memset(&blob, 0, sizeof(blob));
  blob.region_addr = (uint64_t)(uintptr_t)c->region;
  for (int h = 0; h < c->n_hca; h++) {
    blob.rkey[h] = c->hca[h].mr->rkey;
    blob.lid[h] = c->hca[h].lid;
    blob.mtu[h] = (uint32_t)c->hca[h].mtu;
    memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
    for (int p = 0; p < c->world; p++) {
      blob.qp_num[h][p] = (p == c->rank) ? 0 : c->hca[h].qp[p]->qp_num;
    }
  }
  memcpy(out, &blob, sizeof(blob));
  return 0;
}

// Move local HCA h's queue pair for rank p to RTS, connected to the peer's HCA r.
static int connect_qp(roce_ctx_t* c, int h, int r, int p, const roce_blob_t* peer) {
  roce_hca_t* hca = &c->hca[h];
  struct ibv_qp_attr rtr;
  memset(&rtr, 0, sizeof(rtr));
  rtr.qp_state = IBV_QPS_RTR;
  rtr.path_mtu =
      (enum ibv_mtu)(peer->mtu[r] < (uint32_t)hca->mtu ? peer->mtu[r] : (uint32_t)hca->mtu);
  rtr.dest_qp_num = peer->qp_num[r][c->rank];
  rtr.rq_psn = 0;
  rtr.max_dest_rd_atomic = 1;
  rtr.min_rnr_timer = 12;
  rtr.ah_attr.is_global = 1;
  rtr.ah_attr.dlid = peer->lid[r];
  rtr.ah_attr.sl = 0;
  rtr.ah_attr.src_path_bits = 0;
  rtr.ah_attr.port_num = ROCE_PORT;
  memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[r], 16);
  rtr.ah_attr.grh.sgid_index = (uint8_t)c->gid_index;
  rtr.ah_attr.grh.hop_limit = 64;
  rtr.ah_attr.grh.traffic_class = (uint8_t)c->traffic_class;
  rtr.ah_attr.grh.flow_label = 0;
  int rc = ibv_modify_qp(hca->qp[p], &rtr,
                         IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                             IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  if (rc != 0) {
    set_err(c, "ibv_modify_qp(RTR)", rc);
    return -1;
  }
  struct ibv_qp_attr rts;
  memset(&rts, 0, sizeof(rts));
  rts.qp_state = IBV_QPS_RTS;
  rts.timeout = 14;
  rts.retry_cnt = 7;
  rts.rnr_retry = 7;
  rts.sq_psn = 0;
  rts.max_rd_atomic = 1;
  rc = ibv_modify_qp(hca->qp[p], &rts,
                     IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                         IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
  if (rc != 0) {
    set_err(c, "ibv_modify_qp(RTS)", rc);
    return -1;
  }
  return 0;
}

// routes holds world * n_rail * 2 ints: for peer p and rail k, the local HCA
// index then the peer's HCA index of the link that carries the rail (the
// entries for this rank are ignored).  Both ends must pass mirrored routes.
int roce_connect(roce_ctx_t* c, const void* blobs, uint64_t blobs_len, const int32_t* routes,
                 int n_rail) {
  if (blobs_len < sizeof(roce_blob_t) * (uint64_t)c->world) {
    snprintf(c->err, sizeof(c->err), "peer blob buffer too small");
    return -1;
  }
  if (n_rail < 1 || n_rail > ROCE_MAX_RAILS) {
    snprintf(c->err, sizeof(c->err), "invalid rail count %d", n_rail);
    return -1;
  }
  const roce_blob_t* all = (const roce_blob_t*)blobs;
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank) {
      continue;
    }
    for (int k = 0; k < n_rail; k++) {
      int h = routes[(p * n_rail + k) * 2];
      int r = routes[(p * n_rail + k) * 2 + 1];
      if (h < 0 || h >= c->n_hca || r < 0 || r >= ROCE_MAX_HCAS) {
        snprintf(c->err, sizeof(c->err), "invalid route to rank %d rail %d: %d -> %d", p, k, h, r);
        return -1;
      }
      for (int j = 0; j < k; j++) {
        if (c->rail_hca[p][j] == h) {
          snprintf(c->err, sizeof(c->err), "rank %d rails %d and %d share HCA %d", p, j, k, h);
          return -1;
        }
      }
      c->rail_hca[p][k] = h;
    }
  }
  c->n_rail = n_rail;
  for (int p = 0; p < c->world; p++) {
    if (p == c->rank) {
      continue;
    }
    c->peer_addr[p] = all[p].region_addr;
    for (int k = 0; k < n_rail; k++) {
      int h = c->rail_hca[p][k];
      int r = routes[(p * n_rail + k) * 2 + 1];
      c->peer_rkey[k][p] = all[p].rkey[r];
      if (connect_qp(c, h, r, p, &all[p]) != 0) {
        return -1;
      }
      struct ibv_send_wr* dw = &c->tmpl_data_wr[p][k];
      memset(dw, 0, sizeof(*dw));
      dw->wr_id = (uint64_t)p;
      dw->num_sge = 1;
      dw->opcode = IBV_WR_RDMA_WRITE;
      dw->wr.rdma.rkey = c->peer_rkey[k][p];

      struct ibv_send_wr* fw = &c->tmpl_flag_wr[p][k];
      memset(fw, 0, sizeof(*fw));
      fw->wr_id = (uint64_t)p;
      fw->num_sge = 1;
      fw->opcode = IBV_WR_RDMA_WRITE;
      fw->send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
      fw->wr.rdma.rkey = c->peer_rkey[k][p];
    }
  }
  return 0;
}

static int drain_cq(roce_ctx_t* c, int h) {
  struct ibv_wc wc[32];
  int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
  if (n < 0) {
    set_err(c, "ibv_poll_cq", errno);
    return -1;
  }
  for (int i = 0; i < n; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      snprintf(c->err, sizeof(c->err), "RDMA write to rank %u failed: %s (vendor_err 0x%x, seq %u)",
               (unsigned)wc[i].wr_id, ibv_wc_status_str(wc[i].status), wc[i].vendor_err,
               c->last_seq);
      return -1;
    }
    c->hca[h].outstanding[wc[i].wr_id] -= 1;
    c->hca[h].total_outstanding -= 1;
    c->hca[h].writes_completed += 1;
    c->writes_completed += 1;
  }
  return 0;
}

// Post op seq to every peer: one payload stripe plus its flag write per rail, each on
// the HCA routed to that peer for the rail.
//
// When is_scatter == 0 (default one-shot broadcast / two-shot Phase 2 all-gather),
// every peer p != rank receives nbytes starting at send[slot].
// When is_scatter != 0 (two-shot Phase 1 reduce-scatter, bit 2 in the slot descriptor),
// peer p != rank receives nbytes starting at send[slot] + p * nbytes into peer p's
// recv[rank][slot].
static int post_op(roce_ctx_t* c, uint32_t seq, uint32_t nbytes, int is_scatter) {
  if (nbytes == 0 || nbytes % 16 != 0) {
    snprintf(c->err, sizeof(c->err),
             "RoCE payload size must be a positive multiple of 16 bytes, got %u", nbytes);
    return -1;
  }
  if (is_scatter) {
    if ((uint64_t)c->world * (uint64_t)nbytes > c->slot_bytes) {
      snprintf(c->err, sizeof(c->err),
               "RoCE scatter payload world(%d)*nbytes(%u) exceeds slot_bytes(%zu)", c->world,
               nbytes, c->slot_bytes);
      return -1;
    }
  } else if ((uint64_t)nbytes > c->slot_bytes) {
    snprintf(c->err, sizeof(c->err), "RoCE payload nbytes(%u) exceeds slot_bytes(%zu)", nbytes,
             c->slot_bytes);
    return -1;
  }
  uint32_t slot = seq & 1u;
  uint8_t* send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
  // Fold the exact byte count and scatter bit into the existing inline
  // flag. Bits 0 and 1 are unchanged. The previous arrival in this slot
  // was seq-2, so bit 1 MUST differ even at wrap, regardless of size.
  // The initially zero flags cannot match first arrivals 1 or 2. At a
  // given seq, unequal descriptors cannot match (XOR is injective).
  uint32_t arrival = seq ^ nbytes ^ (is_scatter ? 4u : 0u);
  uint32_t total_packs = nbytes / 16;
  for (int step = 0; step < c->world; step++) {
    int p = c->rotate_peers ? ((c->rank + 1 + step) % c->world) : step;
    if (p == c->rank) {
      continue;
    }
    uint8_t* peer_send = is_scatter ? (send + (size_t)p * (size_t)nbytes) : send;
    uint32_t pack_offset = 0;
    for (int k = 0; k < c->n_rail; k++) {
      int h = c->rail_hca[p][k];
      roce_hca_t* hca = &c->hca[h];
      // Two work requests per stripe; keep the queue at most a quarter
      // full so a provider that needs extra entries can never fail a post.
      while (hca->outstanding[p] >= ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) {
          return -1;
        }
        // A peer that stopped acknowledging keeps the QP retrying for
        // a long time; honour a stop request instead of blocking
        // roce_stop (and so teardown) behind it.
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
          snprintf(c->err, sizeof(c->err),
                   "RoCE proxy stopped with %u writes outstanding to rank %d", hca->outstanding[p],
                   p);
          return -1;
        }
      }
      uint32_t stripe_packs = total_packs / (uint32_t)c->n_rail;
      if ((uint32_t)k < total_packs % (uint32_t)c->n_rail) {
        stripe_packs += 1;
      }
      uint32_t stripe_bytes = stripe_packs * 16;
      uint64_t byte_offset = (uint64_t)pack_offset * 16;
      uint64_t remote = c->peer_addr[p];
      struct ibv_sge flag_sge = {
          .addr = (uint64_t)(uintptr_t)&arrival,
          .length = 4,
          .lkey = 0,
      };
      struct ibv_send_wr flag_wr;
      struct ibv_send_wr data_wr;
      struct ibv_sge data_sge;
      struct ibv_send_wr* first_wr = &flag_wr;
      if (c->proxy_tune) {
        flag_wr = c->tmpl_flag_wr[p][k];
        flag_wr.sg_list = &flag_sge;
        flag_wr.wr.rdma.remote_addr =
            remote + c->flag_off +
            (((uint64_t)c->rank * ROCE_SLOTS + slot) * (uint64_t)c->n_rail + (uint64_t)k) *
                ROCE_FLAG_STRIDE;
        if (stripe_bytes != 0) {
          data_sge = (struct ibv_sge){
              .addr = (uint64_t)(uintptr_t)(peer_send + byte_offset),
              .length = stripe_bytes,
              .lkey = hca->mr->lkey,
          };
          data_wr = c->tmpl_data_wr[p][k];
          data_wr.next = &flag_wr;
          data_wr.sg_list = &data_sge;
          data_wr.wr.rdma.remote_addr = remote + c->recv_off +
                                        ((uint64_t)c->rank * ROCE_SLOTS + slot) * c->slot_bytes +
                                        byte_offset;
          first_wr = &data_wr;
        }
      } else {
        memset(&flag_wr, 0, sizeof(flag_wr));
        flag_wr.wr_id = (uint64_t)p;
        flag_wr.sg_list = &flag_sge;
        flag_wr.num_sge = 1;
        flag_wr.opcode = IBV_WR_RDMA_WRITE;
        flag_wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        flag_wr.wr.rdma.remote_addr =
            remote + c->flag_off +
            (((uint64_t)c->rank * ROCE_SLOTS + slot) * (uint64_t)c->n_rail + (uint64_t)k) *
                ROCE_FLAG_STRIDE;
        flag_wr.wr.rdma.rkey = c->peer_rkey[k][p];
        if (stripe_bytes != 0) {
          data_sge = (struct ibv_sge){
              .addr = (uint64_t)(uintptr_t)(peer_send + byte_offset),
              .length = stripe_bytes,
              .lkey = hca->mr->lkey,
          };
          memset(&data_wr, 0, sizeof(data_wr));
          data_wr.wr_id = (uint64_t)p;
          data_wr.next = &flag_wr;
          data_wr.sg_list = &data_sge;
          data_wr.num_sge = 1;
          data_wr.opcode = IBV_WR_RDMA_WRITE;
          data_wr.wr.rdma.remote_addr = remote + c->recv_off +
                                        ((uint64_t)c->rank * ROCE_SLOTS + slot) * c->slot_bytes +
                                        byte_offset;
          data_wr.wr.rdma.rkey = c->peer_rkey[k][p];
          first_wr = &data_wr;
        }
      }
      struct ibv_send_wr* bad = NULL;
      int rc = ibv_post_send(hca->qp[p], first_wr, &bad);
      if (rc != 0) {
        set_err(c, "ibv_post_send", rc);
        return -1;
      }
      hca->outstanding[p] += 1;
      hca->total_outstanding += 1;
      hca->bytes_posted += stripe_bytes;
      pack_offset += stripe_packs;
    }
  }
  c->ops_posted += 1;
  if (is_scatter) {
    c->scatter_ops_posted += 1;
  }
  for (int h = 0; h < c->n_hca; h++) {
    if (drain_cq(c, h) != 0) {
      return -1;
    }
  }
  return 0;
}

static void isolate_proxy_cpu_from_siblings(int pin_cpu, pid_t proxy_tid) {
  // Clear pin_cpu from every sibling thread in this process whose affinity mask
  // includes pin_cpu and at least one other CPU (preserving single-CPU pins and
  // any pre-existing subsets), so Python/PyTorch/OpenMP/NCCL workers cannot
  // preempt the proxy thread and future child threads inherit the exclusion.
  DIR* d = opendir("/proc/self/task");
  if (d == NULL) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_ISSET(pin_cpu, &mask) &&
        CPU_COUNT(&mask) > 1) {
      CPU_CLR(pin_cpu, &mask);
      (void)sched_setaffinity(0, sizeof(mask), &mask);
    }
    return;
  }
  struct dirent* ent;
  while ((ent = readdir(d)) != NULL) {
    if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
      continue;
    }
    pid_t tid = (pid_t)strtol(ent->d_name, NULL, 10);
    if (tid <= 0 || tid == proxy_tid) {
      continue;
    }
    cpu_set_t tmask;
    CPU_ZERO(&tmask);
    if (sched_getaffinity(tid, sizeof(tmask), &tmask) == 0 && CPU_ISSET(pin_cpu, &tmask) &&
        CPU_COUNT(&tmask) > 1) {
      CPU_CLR(pin_cpu, &tmask);
      (void)sched_setaffinity(tid, sizeof(tmask), &tmask);
    }
  }
  closedir(d);
}

static void* proxy_main(void* arg) {
  roce_ctx_t* c = (roce_ctx_t*)arg;
  pid_t my_tid = (pid_t)syscall(SYS_gettid);
  if (c->proxy_pin_cpu >= 0) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(c->proxy_pin_cpu, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
  }
  if (c->proxy_rt) {
    struct sched_param sp;
    memset(&sp, 0, sizeof(sp));
    sp.sched_priority = 50;
    int rt_rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    if (rt_rc == 0) {
      atomic_store_explicit(&c->proxy_rt_status, 1, memory_order_release);
    } else {
      atomic_store_explicit(&c->proxy_rt_status, 1000 + rt_rc, memory_order_release);
      fprintf(stderr,
              "[b12x.roce] B12X_ROCE_PROXY_RT=1: pthread_setschedparam(SCHED_FIFO, 50) failed: %s "
              "(add --cap-add SYS_NICE --ulimit rtprio=99:99 to docker run)\n",
              strerror(rt_rc));
    }
  } else {
    atomic_store_explicit(&c->proxy_rt_status, 0, memory_order_release);
  }
  atomic_store_explicit(&c->proxy_tid, (int)my_tid, memory_order_release);
  volatile uint32_t* ctrl = (volatile uint32_t*)(c->region + c->ctrl_off);
  // Spin while ops are flowing.  After ROCE_IDLE_SPINS polls without a
  // doorbell, request a short nanosleep between polls (the OS decides the
  // actual delay) so an idle runtime does not hold a core next to the
  // serving process.  The missed-doorbell catch-up below keeps the protocol
  // correct however long the thread is away.
  uint64_t idle = 0;
  const struct timespec nap = {0, 20000};
  while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
    uint32_t seq = __atomic_load_n(&ctrl[0], __ATOMIC_ACQUIRE);
    if (seq == c->last_seq) {
      idle++;
      if (idle % 64 == 0) {
        for (int h = 0; h < c->n_hca; h++) {
          if (c->proxy_tune && c->hca[h].total_outstanding == 0) {
            continue;
          }
          if (drain_cq(c, h) != 0) {
            atomic_store(&c->failed, 1);
            return NULL;
          }
        }
      }
      if (idle >= ROCE_IDLE_SPINS) {
        nanosleep(&nap, NULL);
      }
      continue;
    }
    idle = 0;
    // The doorbell holds only the newest sequence.  Our kernel for op N
    // completes on the peers' payloads alone, so op N+1 can ring before
    // this thread has seen op N (it slept, or the scheduler moved it).
    // Peers cannot get further than one op ahead of us, so at most
    // ROCE_SLOTS doorbells are pending and every send slot is intact:
    // post each missed sequence in order using its per-slot byte count.
    uint32_t pending = seq - c->last_seq;
    if (pending > ROCE_SLOTS) {
      snprintf(c->err, sizeof(c->err), "doorbell skipped %u ops (last %u, now %u)", pending,
               c->last_seq, seq);
      atomic_store(&c->failed, 1);
      return NULL;
    }
    for (uint32_t s = c->last_seq + 1; pending > 0; s++, pending--) {
      uint32_t slot = s & 1u;
      // Every launch replaces this slot's descriptor. Even at seq=0 or
      // after 2^32 intervening broadcasts no old scatter tag can survive.
      uint32_t descriptor = __atomic_load_n(&ctrl[4 + slot], __ATOMIC_RELAXED);
      int is_scatter = (descriptor & 4u) != 0;
      uint32_t nbytes = descriptor & ~4u;
      if (post_op(c, s, nbytes, is_scatter) != 0) {
        atomic_store(&c->failed, 1);
        return NULL;
      }
      c->last_seq = s;
    }
  }
  return NULL;
}

int roce_start(roce_ctx_t* c) {
  if (atomic_load(&c->running)) {
    return 0;
  }
  if (!c->started) {
    // A restart continues from the last posted sequence so ops that rang
    // the doorbell while the thread was stopped are still posted.
    volatile uint32_t* ctrl = (volatile uint32_t*)(c->region + c->ctrl_off);
    c->last_seq = ctrl[0];
    c->started = 1;
  }
  atomic_store(&c->failed, 0);
  atomic_store(&c->proxy_tid, 0);
  atomic_store(&c->running, 1);
  int rc = pthread_create(&c->thread, NULL, proxy_main, c);
  if (rc != 0) {
    atomic_store(&c->running, 0);
    set_err(c, "pthread_create", rc);
    return -1;
  }
  if ((c->proxy_tune && c->proxy_pin_cpu >= 0) || c->proxy_rt) {
    // Wait briefly for proxy_main to publish its TID (and RT status) before
    // returning, and when proxy_tune is enabled exclude proxy_pin_cpu from all
    // sibling threads (and future children).
    struct timespec ts = {0, 100000};
    int ptid = 0;
    for (int i = 0; i < 1000; i++) {
      ptid = atomic_load_explicit(&c->proxy_tid, memory_order_acquire);
      if (ptid > 0) {
        break;
      }
      nanosleep(&ts, NULL);
    }
    if (ptid > 0 && c->proxy_tune && c->proxy_pin_cpu >= 0) {
      isolate_proxy_cpu_from_siblings(c->proxy_pin_cpu, (pid_t)ptid);
    }
  }
  return 0;
}

void roce_stop(roce_ctx_t* c) {
  if (atomic_exchange(&c->running, 0)) {
    pthread_join(c->thread, NULL);
  }
}

int roce_failed(roce_ctx_t* c) { return atomic_load(&c->failed); }

const char* roce_error(roce_ctx_t* c) { return c->err; }

uint64_t roce_stat(roce_ctx_t* c, int which) {
  switch (which) {
    case 0:
      return c->ops_posted;
    case 1:
      return c->writes_completed;
    case 2:
      return c->last_seq;
    case 3:
      return (uint64_t)atomic_load_explicit(&c->proxy_rt_status, memory_order_acquire);
    case 4:
      return c->proxy_pin_cpu >= 0 ? (uint64_t)(c->proxy_pin_cpu + 1) : 0u;
    case 5:
      return c->scatter_ops_posted;
    default:
      return 0;
  }
}

uint64_t roce_hca_stat(roce_ctx_t* c, int hca, int which) {
  if (hca < 0 || hca >= c->n_hca) {
    return -1;
  }
  switch (which) {
    case 0:
      return c->hca[hca].writes_completed;
    case 1:
      return c->hca[hca].bytes_posted;
    default:
      return 0;
  }
}

void roce_destroy(roce_ctx_t* c) {
  if (c == NULL) {
    return;
  }
  roce_stop(c);
  for (int h = 0; h < ROCE_MAX_HCAS; h++) {
    roce_hca_t* hca = &c->hca[h];
    for (int p = 0; p < ROCE_MAX_PEERS; p++) {
      if (hca->qp[p] != NULL) {
        ibv_destroy_qp(hca->qp[p]);
      }
    }
    if (hca->cq != NULL) {
      ibv_destroy_cq(hca->cq);
    }
    if (hca->mr != NULL) {
      ibv_dereg_mr(hca->mr);
    }
    if (hca->pd != NULL) {
      ibv_dealloc_pd(hca->pd);
    }
    if (hca->ctx != NULL) {
      ibv_close_device(hca->ctx);
    }
  }
  free(c);
}
