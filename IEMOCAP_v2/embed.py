from corpus import *
import numpy as np,onnx,onnxruntime as ort
from tokenizers import Tokenizer
def convert():
    m=onnx.load('model.onnx')
    name=m.graph.node[-1].input[0]
    del m.graph.node[-1]
    del m.graph.output[:]
    m.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[1,None,896]))
    used={s for n in m.graph.node for s in n.input}
    for a in list(m.graph.initializer):
        if a.name not in used:m.graph.initializer.remove(a)
    onnx.save(m,'encoder.onnx')
if __name__=='__main__':
    convert()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    model=ort.InferenceSession('encoder.onnx',opt,providers=['CPUExecutionProvider'])
    tok=Tokenizer.from_file('tokenizer.json')
    past={i.name:np.zeros((1,2,0,64),np.float32) for i in model.get_inputs() if 'past' in i.name}
    data=load()
    cache={}
    for i,t in enumerate(data.text):
        if t not in cache:
            ids=tok.encode(t+'<|im_end|>').ids
            n=len(ids)
            h=model.run(None,dict(input_ids=np.array([ids],dtype=np.int64),attention_mask=np.ones((1,n),np.int64),position_ids=np.arange(n,dtype=np.int64)[None,:],**past))[0][0]
            cache[t]=np.r_[h[:-1].mean(0),h[-1]]
        if i%250==0: print(i,flush=True)
    np.save('q.npy',np.array([cache[t] for t in data.text]))
