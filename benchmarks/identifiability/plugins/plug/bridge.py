"""Postprocess a frozen portable run. Supply pre-recovery ranks, zero for rejected points."""
from features import features, Neighborhood, np, csr_matrix, connected_components
def reconnect(x, labels, rank):
    h = features(x,labels,rank)
    good = (h.reach <= 2.45) & (h.left >= .5) & (h.right >= .5)
    nbr = Neighborhood(x)
    near = nbr.neighbors[:,:4]
    i = np.repeat(np.arange(len(x)),4)
    j = near.ravel()
    ok = ((i<j) & (labels[i]==labels[j]) & (near[j]==i[:,None]).any(1)
          & (np.linalg.norm(x[i]-x[j],axis=1)<=2.45*np.minimum(nbr.pitch[i],nbr.pitch[j])))
    a = np.r_[i[ok],h.i.to_numpy(int)[good]]
    b = np.r_[j[ok],h.j.to_numpy(int)[good]]
    adj = csr_matrix((np.ones(len(a)),(a,b)),shape=(len(x),)*2)
    return connected_components(adj,directed=False)[1]
