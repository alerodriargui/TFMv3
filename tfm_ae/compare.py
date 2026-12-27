"""Train and compare four reconstruction models using the existing evaluation."""
import argparse
import csv
import json
import time
from pathlib import Path
from dataclasses import replace
import torch
from . import experiment as ex
from .data import RadiographDataset, split_dir, resolve_data_root
from .baselines import VAE, GAN, Diffusion

def train_baseline(name, config, device):
    model={"vae":lambda:VAE(config.image_size),"gan":lambda:GAN(config.image_size),
           "diffusion":Diffusion}[name]().to(device)
    train=ex._loader(RadiographDataset.normal_only(split_dir(config.data_root,"train"),
        config.image_size,config.max_train_images,config.seed),config.batch_size,True)
    val=ex._loader(RadiographDataset.normal_only(split_dir(config.data_root,"val"),
        config.image_size,config.max_eval_images_per_class,config.seed),config.batch_size,False)
    opt=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    history=[]
    if name=="gan":
        gopt=torch.optim.Adam(model.generator.parameters(),lr=config.learning_rate,betas=(0,.9))
        dopt=torch.optim.Adam(model.critic.parameters(),lr=config.learning_rate,betas=(0,.9))
        for epoch in range(config.epochs):
            model.train()
            for x,_,_ in train:
                model.gan_step(x.to(device),gopt,dopt)
            print("GAN adversarial epoch",epoch+1,flush=True)
        for module in (model.generator,model.critic):
            module.requires_grad_(False)
        opt=torch.optim.Adam(model.encoder.parameters(),lr=config.learning_rate)
    best=float("inf")
    for epoch in range(1,config.epochs+1):
        started=time.perf_counter()
        model.train()
        total=seen=0
        for x,_,_ in train:
            x=x.to(device)
            opt.zero_grad(set_to_none=True)
            loss=model.encoder_loss(x) if name=="gan" else model.loss(x)
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(x)
            seen+=len(x)
        model.eval()
        value=count=0
        with torch.no_grad():
            for x,_,_ in val:
                x=x.to(device)
                loss=(model.loss(x) if name=="diffusion" else
                      torch.nn.functional.mse_loss(model(x),x))
                value+=float(loss)*len(x)
                count+=len(x)
        value/=count
        history.append(dict(epoch=epoch,train_loss=total/seen,validation_value=value,
                            seconds=time.perf_counter()-started))
        print(name,history[-1],flush=True)
        if value<best:
            best=value
            selected=epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    config.output_dir.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model_name=name,image_size=config.image_size,model_state=state,
                    selected_epoch=selected),config.output_dir/"model.pt")
    return model,history,selected

def run_one(name,config):
    if name=="dae":
        return ex.run(config)
    # Reuse the complete existing evaluation, including localization.
    original=ex.train_dae
    root=ex.PROJECT_ROOT
    try:
        ex.train_dae=lambda c,d:train_baseline(name,c,d)
        # Keep the legacy DAE checkpoint untouched.
        ex.PROJECT_ROOT=config.output_dir
        report=ex.run(config)
        report["model"]=name
        report["gan_adversarial_epochs"]=config.epochs if name=="gan" else 0
        legacy=config.output_dir/"checkpoints"/"modelo_autoencoder.pt"
        if legacy.exists():
            legacy.unlink()
        (config.output_dir/"metrics.json").write_text(json.dumps(report,indent=2))
        return report
    finally:
        ex.train_dae=original
        ex.PROJECT_ROOT=root

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path)
    p.add_argument("--output-root",type=Path,default=Path("results/comparison"))
    p.add_argument("--models",nargs="+",choices=["dae","vae","gan","diffusion"],default=["dae","vae","gan","diffusion"])
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    p.add_argument("--max-train-images",type=int)
    p.add_argument("--max-eval-images-per-class",type=int)
    a=p.parse_args()
    root=resolve_data_root(a.data_root)
    a.output_root.mkdir(parents=True,exist_ok=True)
    for name in a.models:
        for seed in a.seeds:
            config=ex.ExperimentConfig(data_root=root,output_dir=a.output_root/f"{name}_seed{seed}",
                epochs=a.epochs,batch_size=a.batch_size,seed=seed,
                max_train_images=a.max_train_images,max_eval_images_per_class=a.max_eval_images_per_class)
            metrics=config.output_dir/"metrics.json"
            if metrics.exists():
                r=json.loads(metrics.read_text())
                old=r["config"]
                if any(old.get(k)!=getattr(config,k) for k in ("epochs","batch_size","seed","max_train_images","max_eval_images_per_class")):
                    raise ValueError(f"Existing incompatible run: {metrics}; choose another output root")
                print("Skipping completed run",metrics,flush=True)
            else:
                r=run_one(name,config)
            rows=[]
            for path in sorted(a.output_root.glob("*_seed*/metrics.json")):
                report=json.loads(path.read_text())
                rows.append(dict(model=path.parent.name.split("_seed")[0],seed=report["config"]["seed"],**report["test"],seconds=report["elapsed_seconds"],scientific_run=report["scientific_run"]))
            with (a.output_root/"comparison.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
if __name__=="__main__":
    main()
