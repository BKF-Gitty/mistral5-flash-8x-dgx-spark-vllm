"""A tool value whose schema names no type must arrive as the model wrote it (vllm issue 70330). Runs in the image, no GPU."""
import json
from vllm.parser.engine.parser_engine import ParserEngine as P
def go(v,s): return P._coerce_dict({"v":v},{"v":s})[0]["v"]
ANY=[483.5,17,-3,None,True,False,"17","null",[1,"2",None],{"a":5}]
for s in ({}, {"description":"string, number or formula"}, {"$ref":"#/$defs/X"}, {"anyOf":[{"type":"string"},{}]}):
    for v in ANY:
        g=go(json.loads(json.dumps(v)),s); assert g==v and type(g) is type(v),(v,s,g)
        if s=={}: 
            g=go([json.loads(json.dumps(v))],{"type":"array","items":{}})[0]; assert g==v and type(g) is type(v),("item",v,g)
# declared types keep today's behaviour
assert go(5,{"type":"string"})=="5"; assert go("5",{"type":"integer"})==5; assert go("true",{"type":"boolean"}) is True
assert go("null",{"type":["string","null"]}) is None; assert go(5,{"anyOf":[{"type":"string"},{"type":"null"}]})=="5"; assert go(2,{"enum":["1","2"]})=="2"
assert go(["1"],{"type":"array","items":{"type":"integer"}})==[1]
print("UNTYPED ARGS TEST PASSED")
