"""Reproduce the material-product hue audit from retained small patch arrays.

This classifies RGB products, not geometric vertex order. FP16 precision is
required by Falcor BasicMaterialData.slang and BasicMaterial::setBaseColor.
"""
from pathlib import Path
import numpy as np
from analyze_quilt_chromatic_noise import OUT
from single_view_equal_time import read,write,sha

MATERIALS=dict(white=[.725,.71,.68],red=[.63,.065,.05],green=[.14,.45,.091],emission=[85,60,20])

def palette(precision):
    w,r,g=[np.asarray(MATERIALS[k],dtype=precision).astype('f8') for k in ['white','red','green']]
    light=np.asarray(MATERIALS['emission']);labels=[];colors=[]
    for nw in range(1,8):
        for nr in range(8-nw):
            for ng in range(8-nw-nr):
                v=light*w**nw*r**nr*g**ng;labels.append([nw,nr,ng]);colors.append(v/v.sum())
    return labels,np.asarray(colors)

def classify(images,precision):
    labels,colors=palette(precision)
    x=images.reshape(-1,3).astype('f8');x=x[x.sum(1)>1e-10];x=x/x.sum(1,keepdims=True)
    distances=np.full(len(x),np.inf);ids=np.zeros(len(x),int)
    for i,c in enumerate(colors):
        d=np.max(abs(x-c),axis=1);better=d<distances;distances[better]=d[better];ids[better]=i
    counts=np.bincount(ids,minlength=len(colors));order=np.argsort(counts)[::-1]
    return dict(sampleCount=len(x),fractionWithin1e_5=float(np.mean(distances<1e-5)),
        fractionWithin1e_6=float(np.mean(distances<1e-6)),
        distancePercentiles=np.percentile(distances,[0,50,90,99,100]).tolist(),
        modes=[dict(vertices=labels[k],fraction=float(counts[k]/len(x)),chromaticity=colors[k].tolist()) for k in order if counts[k]])

def main():
    result=dict(materials=MATERIALS,method='Nearest L-infinity RGB-sum chromaticity among emission * white^nw * red^nr * green^ng; nw>=1, total diffuse vertices<=7. Only nonzero samples. Colors are spectral products and do not identify geometric path order.',
        precisionSource='Falcor Source/Falcor/Scene/Material/BasicMaterialData.slang:54 and BasicMaterial.cpp:568-570',
        quantizedArms={},scriptSHA256=sha(Path(__file__)))
    for precision in ['f2','f4']:
        result['quantizedArms'][precision]={}
        for arm in ['TSSA-8','TSSS','PT']:
            p=OUT/(arm+'-patches.npz');r=classify(np.load(p)['images'],precision)
            r['patchesSHA256']=sha(p);result['quantizedArms'][precision][arm]=r
    write(OUT/'material-product-palette.json',result)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())

if __name__=='__main__':main()
