import wave, sys, numpy as np
def stats(path):
    w=wave.open(path); sr=w.getframerate(); x=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(float)/32768
    hop=int(0.02*sr); fr=x[:len(x)//hop*hop].reshape(-1,hop); e=20*np.log10(np.sqrt((fr**2).mean(1))+1e-9)
    on=(e>-30).astype(int); bursts=np.sum(np.diff(on)==1)/(len(x)/sr/60)
    f0=[]; step=int(0.03*sr); win=int(0.04*sr)
    for i in range(0,len(x)-win,step):
        seg=x[i:i+win]
        if 20*np.log10(np.sqrt((seg**2).mean())+1e-9)<-28: continue
        seg=seg-seg.mean(); ac=np.correlate(seg,seg,'full')[len(seg)-1:]
        lo,hi=int(sr/400),int(sr/70)
        if hi>=len(ac): continue
        lag=lo+np.argmax(ac[lo:hi])
        if ac[lag]>0.3*ac[0]: f0.append(sr/lag)
    f0=np.array(f0)
    print(path, "| bursts/min %.0f | F0 median %.0f Hz, p10-p90 %.0f-%.0f | pauses>0.4s %.0f%%" % (bursts, np.median(f0), *np.percentile(f0,[10,90]), 100*(1-(e>-35).mean())))
for p in sys.argv[1:]: stats(p)
