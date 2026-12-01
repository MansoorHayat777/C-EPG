import torch, numpy, scipy, h5py
print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available(),flush=True)
if torch.cuda.is_available():print('GPU:',torch.cuda.get_device_name(0),flush=True)
