"""Contemporaneous PT timing controls for the isolated GRIS investigation."""
import statistics as st
from investigate_single_view_gris import Investigation,CAMPAIGN,OUT
from single_view_equal_time import read,write
c=Investigation(CAMPAIGN)
rows={21:[],22:[],69:[]}
for repeat in range(3):
    for spp in ([21,22,69] if repeat%2==0 else [69,22,21]):
        folder=c.worker(f'investigation-gris/pt-controls/pt{spp}-r{repeat}',c.config(False,spp,'timing'))
        rows[spp].append(st.median(read(folder/'timing.json')['samplesMs']))
        write(OUT/'pt-controls/results.json',{str(k):dict(processMedianMs=v,medianMs=st.median(v),cv=st.stdev(v)/st.mean(v) if len(v)>1 else None) for k,v in rows.items() if v})
print(read(OUT/'pt-controls/results.json'),flush=True)
