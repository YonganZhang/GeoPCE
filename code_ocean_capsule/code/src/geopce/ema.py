"""CPU shadow parameters with lossless validation swapping."""
import lightning as L
import torch


class CPUEMA(L.Callback):
    def __init__(self):
        self.shadow={}
        self.step=0
        self.backup={}

    def state_dict(self):
        return {'shadow':self.shadow,'step':self.step}

    def load_state_dict(self,state):
        self.shadow=state['shadow']
        self.step=state['step']

    @staticmethod
    def snapshot(param):
        return param.detach().to(device='cpu',dtype=torch.complex64 if param.is_complex() else torch.float32,
                                 copy=True)

    def on_train_start(self,trainer,model):
        if not self.shadow:
            self.shadow={name:self.snapshot(p) for name,p in model.named_parameters()}

    @torch.no_grad()
    def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
        step=trainer.global_step
        if step<=self.step:
            return
        decay=min(.995,(1+step)/(10+step))
        for name,p in model.named_parameters():
            self.shadow[name].lerp_(self.snapshot(p),1-decay)
        self.step=step

    @torch.no_grad()
    def install(self,model):
        for name,p in model.named_parameters():
            p.copy_(self.shadow[name])

    def on_validation_start(self,trainer,model):
        if trainer.state.fn=='fit':
            self.backup={name:self.snapshot(p) for name,p in model.named_parameters()}
            self.install(model)

    @torch.no_grad()
    def on_validation_end(self,trainer,model):
        if self.backup:
            for name,p in model.named_parameters():
                p.copy_(self.backup[name])
            self.backup={}
