import sys,torch,importlib.util
from torch.utils.flop_counter import FlopCounterMode
sys.argv=['x']+['/tmp/crops/crops']*6
src=open('/tmp/bench/bench_models.py').read().split('rows = []')[0]  # defs only
exec(src)
torch.set_num_threads(1)
x=torch.zeros(1,3,160,160)
for a in ['smallcnn','vgg16_bn','alexnet','efficientnet_b0','googlenet','resnet18']:
    n=Net(a).eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad(): n(x)
    print(a, round(fc.get_total_flops()/2/1e9,3),'GMACs')
