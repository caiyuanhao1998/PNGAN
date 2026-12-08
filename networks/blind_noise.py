"""Estimate a plausible noise level from clean sRGB detail when capture metadata is absent."""
import cv2
import numpy as np


def clean_features(rgb):
    """Measure native-pixel detail in 8x8 cells, emphasizing the smoothest 40%."""
    a = rgb.astype(np.float32)
    if min(a.shape[:2]) < 8:
        a = np.pad(a, ((0,max(0,8-a.shape[0])),(0,max(0,8-a.shape[1])),(0,0)), mode='edge')
    h, w = (s//8*8 for s in a.shape[:2])
    a = a[:h,:w]

    def cells(v):
        return v.reshape(h//8,8,w//8,8,3).mean((1,3)).reshape(-1,3)

    smooth = cv2.GaussianBlur(a,(5,5),1)
    high = a - cv2.blur(a,(3,3))
    diagonal = .5*(a[:-1,:-1]+a[1:,1:]-a[:-1,1:]-a[1:,:-1])
    diagonal = np.pad(diagonal,((0,1),(0,1),(0,0)),mode='edge')
    gradient = np.square(np.gradient(smooth,axis=0)) + np.square(np.gradient(smooth,axis=1))
    roughness = cells(gradient).mean(1)
    flat = roughness <= np.quantile(roughness,.4)
    features = []
    for detail in (high,diagonal):
        energy = np.sqrt(cells(detail*detail))
        for sample in (energy,energy[flat]):
            features.extend(np.log1p(np.quantile(sample,[.15,.5,.85],axis=0)).ravel())
    features.extend((np.quantile(a.reshape(-1,3),[.15,.5,.85],axis=0)/255.).ravel())
    return np.asarray(features,dtype=np.float32)


class BlindNoiseLevel:
    """A compact forest evaluated with NumPy; scikit-learn is needed only for fitting."""
    def __init__(self, state):
        self.left, self.right, self.feature, self.threshold, self.value = (
            state[k].cpu().numpy() for k in ('left','right','feature','threshold','value'))

    def predict(self, rgb):
        h,w=rgb.shape[:2]
        ys=np.unique(np.linspace(0,max(0,h-160),min(3,(h+159)//160)).astype(int))
        xs=np.unique(np.linspace(0,max(0,w-160),min(3,(w+159)//160)).astype(int))
        x=np.stack([clean_features(rgb[y:y+160,k:k+160]) for y in ys for k in xs])
        trees=np.arange(len(self.left))[:,None]
        nodes=np.zeros((len(trees),len(x)),dtype=int)
        for _ in range(10):  # Maximum fitted tree depth is nine.
            left=self.left[trees,nodes]
            values=x[np.arange(len(x))[None,:],self.feature[trees,nodes].clip(min=0)]
            child=np.where(values<=self.threshold[trees,nodes],left,self.right[trees,nodes])
            nodes=np.where(left<0,nodes,child)
        levels=np.expm1(self.value[trees,nodes].mean(axis=0))
        return float(np.sqrt(np.square(levels).mean()))

    def batch(self, clean):
        photos=clean.detach().clamp(0,1).mul(255).round().byte().permute(0,2,3,1).cpu().numpy()
        return clean.new_tensor([self.predict(im) for im in photos])


def match_noise_level(clean, generated, desired_dn):
    """Scale one stochastic residual to the estimated RMS, accounting for clipping."""
    target=desired_dn.view(-1,1,1,1)/255.
    residual=generated-clean
    gain=target/residual.square().mean((1,2,3),keepdim=True).clamp_min(1e-12).sqrt()
    for _ in range(2):
        observed=(clean + residual*gain.clamp(0,12)).clamp(0,1)-clean
        gain=gain*target/observed.square().mean((1,2,3),keepdim=True).clamp_min(1e-12).sqrt()
    return (clean + residual*gain.clamp(0,12)).clamp(0,1)
