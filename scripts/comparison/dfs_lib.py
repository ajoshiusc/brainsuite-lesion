import struct, numpy as np
def read_dfs(p):
    with open(p,"rb") as f:
        b=f.read()
    hs,mdo,pdo,nt,nv,ns,ss,no,uvo,vco,lo,vao=struct.unpack("<12i",b[12:60])
    tri=np.frombuffer(b,"<i4",nt*3,hs).reshape(-1,3)
    v=np.frombuffer(b,"<f4",nv*3,hs+nt*12).reshape(-1,3).astype(float)
    attr=np.frombuffer(b,"<f4",nv,vao) if vao>0 else None
    lab=np.frombuffer(b,"<u2",nv,lo) if lo>0 else None
    return dict(v=v,tri=tri,attr=attr,lab=lab)
