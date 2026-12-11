# SPDX-License-Identifier: Apache-2.0
"""Triangle surface distance for the sample reports, including edge contacts."""
import numpy as np
from designblender.core.measure import tri_closest_features


def minimum(body_tree, body, positions, triangles, upper_bound):
    cloth = positions[triangles]
    centers = cloth.mean(1)
    radii = np.linalg.norm(cloth-centers[:,None],axis=2).max(1)+upper_bound+1e-7
    pairs = [(j,i) for i,(p,r) in enumerate(zip(centers,radii))
             for _,_,j,_ in body_tree.find_nearest_range(p,float(r))]
    best = upper_bound
    for offset in range(0,len(pairs),4096):
        ids=np.asarray(pairs[offset:offset+4096])
        a=body.positions[body.triangles[ids[:,0]]]
        b=cloth[ids[:,1]]
        for k in range(3):
            foot,_=tri_closest_features(a[:,k],b[:,0],b[:,1],b[:,2])
            best=min(best,float(np.linalg.norm(a[:,k]-foot,axis=1).min()))
            foot,_=tri_closest_features(b[:,k],a[:,0],a[:,1],a[:,2])
            best=min(best,float(np.linalg.norm(b[:,k]-foot,axis=1).min()))
        for j in range(3):
            for k in range(3):
                p,q=a[:,j],b[:,k]
                u=a[:,(j+1)%3]-p
                v=b[:,(k+1)%3]-q
                w=p-q
                dot=lambda x,y:np.einsum('ij,ij->i',x,y)
                aa,bb,cc,dd,ee=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
                denom=aa*cc-bb*bb
                s=np.clip(np.divide(bb*ee-cc*dd,denom,out=np.zeros_like(denom),where=denom>1e-25),0,1)
                t=(bb*s+ee)/cc
                s=np.where(t<0,np.clip(-dd/aa,0,1),s)
                s=np.where(t>1,np.clip((bb-dd)/aa,0,1),s)
                t=np.clip(t,0,1)
                best=min(best,float(np.linalg.norm(w+s[:,None]*u-t[:,None]*v,axis=1).min()))
    return best
