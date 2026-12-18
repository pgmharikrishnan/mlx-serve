import numpy as np

def values(n, seed):
    return np.array([(((i*37+seed*13)%101)-50)/100 for i in range(n)],np.float32)
def silu(x): return x/(1+np.exp(-x))
def norm(x): return x/np.sqrt((x*x).sum(axis=-1,keepdims=True)+1e-6)
T,H,N,D,V,K=3,2,3,32,2,2
q=values(T*H*D,1).reshape(T,H*D); k=values(T*H*N*D,2).reshape(T,H*N*D); v=values(T*H*N*V,3).reshape(T,H*N*V)
x=np.concatenate((q,k,v),axis=1); c=x.shape[1]; w=values(c*K,4).reshape(c,K); hist=np.zeros((K-1,c),np.float32); a=values(T*H,5).reshape(T,H); beta=values(T*H*N,6).reshape(T,H,N); z=values(T*H*V,7).reshape(T,H,V); A=values(H,8); dt=values(H,9); nw=values(H*V,10).reshape(H,V); s=np.zeros((H,V,D),np.float32); out=[]
for t in range(T):
    win=np.concatenate((hist,x[t:t+1]),axis=0); hist=win[-(K-1):]; y=silu((win.T*w).sum(-1)); q1=norm(y[:H*D].reshape(H,D))/np.sqrt(D); k1=norm(y[H*D:H*D+H*N*D].reshape(H,N,D)); v1=y[H*D+H*N*D:].reshape(H,N,V); alpha=np.exp(-np.exp(A)*np.logaddexp(0,a[t]+dt)); s*=alpha[:,None,None]
    for j in range(N):
        b=1/(1+np.exp(-beta[t,:,j])); diff=(v1[:,j,:]-np.einsum('hvd,hd->hv',s,k1[:,j,:]))*b[:,None]; s+=diff[:,:,None]*k1[:,j,None,:]
    o=np.einsum('hvd,hd->hv',s,q1); o*=silu(z[t]); o=o/np.sqrt((o*o).mean(-1,keepdims=True)+1e-5)*nw; out.extend(o.ravel())
want_out=np.array([0.0400904122,0.000566389061,-0.0116786507,0.00687889259,0.00756174465,0.0379812021,-0.0161210715,-0.0015687089,0.0306269934,0.0302938343,-6.47209089e-05,-0.0109155082],np.float32)
want_state=np.array([-0.00028200564,-0.0162314624,0.0212024935,0.00641990174,0.0104560526,0.00778663252,-0.0138045475,0.0191309936],np.float32)
out=np.array(out,np.float32)
assert np.max(np.abs(out-want_out)) < 1e-8, np.max(np.abs(out-want_out))
assert np.max(np.abs(s.ravel()[:8]-want_state)) < 1e-8, s.ravel()[:8]
print('output',', '.join(f'{x:.9g}' for x in out)); print('state sample', ', '.join(f'{x:.9g}' for x in s.ravel()[:8])); print('PASS')
