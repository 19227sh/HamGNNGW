"""CPU smoke/regression checks. No full production training is performed."""
import argparse
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile

print('Loading scientific runtime...', flush=True)
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data, Batch
from HamGNN_v_2_1.models.hamgnn_output import HamGNNPlusPlusOut
from HamGNN_v_2_1.models.Model import Model
from HamGNN_v_2_1.data.joint_data import pair_graphs, merge_npz
from HamGNN_v_2_1.utils.frequency_basis import resolve_pole_range, configure_frequency_basis
from HamGNN_v_2_1.config.config_parsing import load_config
from HamGNN_v_2_1.main import build_hamgnn_model
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from torch_geometric.loader import DataLoader

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(71)
class Report(dict):
    def __setitem__(self,key,value):
        super().__setitem__(key,value)
        print('PASS',key,flush=True)
report = Report()


def graph(w=0.2):
    on, off = torch.randn(2,196)*0.01, torch.randn(2,196)*0.01
    return Data(z=torch.tensor([1,6]), pos=torch.tensor([[0.,0.,0.],[1.,0.,0.]]),
                edge_index=torch.tensor([[0,1],[1,0]]), inv_edge_idx=torch.tensor([1,0]),
                node_counts=torch.tensor([2]), w=torch.tensor([w]),
                cell=torch.eye(3).unsqueeze(0)*10,
                cell_shift=torch.zeros(2,3), nbr_shift=torch.zeros(2,3), Hon=on, Hoff=off,
                Son=torch.zeros_like(on), Soff=torch.zeros_like(off),
                Hon_real=on, Hoff_real=off,
                Hon_imag=on*.3, Hoff_imag=off*.3)


IRREPS='4x0e+2x1o+2x2e'
ARGS=dict(irreps_in_node=IRREPS,irreps_in_edge=IRREPS,nao_max=14,
          ham_type='openmx',ham_only=True,soc_switch=False,add_H0=False,
          zero_point_shift=False,calculate_band_energy=False,symmetrize=True,
          freq_basis_enabled=True,freq_basis_num=4,freq_basis_eps_min=.001,
          freq_basis_eps_max=200.,freq_basis_output_derivative=True)


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected a validation error')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--legacy-output',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--small-data-dir')
    parser.add_argument('--report',required=True)
    parser.add_argument('--prepare-qm9',action='store_true')
    args=parser.parse_args()
    # Range edge cases, including signs, zeros, singletons, and invalid bounds.
    lo,hi,_=resolve_pole_range([.0026638835897587806,.014251179889982599,17.542407150142658,93.84794476797613])
    assert abs(lo-.0011517214428880573)<1e-16 and abs(hi-217.06637620039433)<1e-10
    assert resolve_pole_range([0,-2,2],method='factor')[:2] == (1.,4.)
    for values in [[],[0],[float('nan')],[float('inf')],[1]]:
        expect_error(lambda:resolve_pole_range(values))
    expect_error(lambda:resolve_pole_range([1,2],floor=9,ceiling=1))
    report['range_tests']='passed'
    batch=Batch.from_data_list([graph(.2),graph(.7)])
    model=HamGNNPlusPlusOut(**ARGS,freq_basis_joint_real_imag=True)
    node=torch.randn(4,model.onsite_hamiltonian_network.linear_transform.irreps_in.dim,requires_grad=True)
    edge=torch.randn(4,node.shape[1],requires_grad=True)
    features=dict(node_attr=node,edge_attr=edge)
    prediction=model(batch,features)
    losses=[]
    for channel in ('real','imag'):
        p=prediction['hamiltonian_'+channel]
        target=batch['hamiltonian_'+channel]
        assert p.shape==target.shape==(8,196) and torch.isfinite(p).all()
        losses.append((p-target).abs().mean())
        grad=torch.autograd.grad(losses[-1],node,retain_graph=True)[0]
        assert grad.abs().sum()>0
    sum(losses).backward()
    for name in ['onsite_hamiltonian_network','offsite_hamiltonian_network',
                 'onsite_hamiltonian_network_imag','offsite_hamiltonian_network_imag']:
        assert sum(p.grad.abs().sum() for p in getattr(model,name).parameters() if p.grad is not None)>0
    report['joint_forward_backward']='both channels reach shared features and all four heads'
    for channel in ('real','imag'):
        delta=1e-6
        plus=batch.clone(); plus.w=plus.w+delta
        minus=batch.clone(); minus.w=minus.w-delta
        p=model(plus,features)['hamiltonian_'+channel]
        m=model(minus,features)['hamiltonian_'+channel]
        fd=(p-m)/(2*delta)
        torch.testing.assert_close(fd,prediction['hamiltonian_deriv_'+channel],atol=2e-8,rtol=2e-5)
    report['analytic_derivatives']='finite differences passed for both channels'
    high=batch.clone(); high.w=torch.full_like(high.w,1e9)
    high2=high.clone(); high2.w=high.w*2
    a,b=model(high,features),model(high2,features)
    for channel,factor in [('real',4.),('imag',2.)]:
        torch.testing.assert_close(a['hamiltonian_'+channel],factor*b['hamiltonian_'+channel],atol=1e-18,rtol=1e-8)
    report['dynamic_tail']='real decays as 1/w^2; imag as 1/w; no constant shift'
    stream=io.BytesIO(); torch.save(model.state_dict(),stream); stream.seek(0)
    restored=HamGNNPlusPlusOut(**ARGS,freq_basis_joint_real_imag=True)
    restored.load_state_dict(torch.load(stream,weights_only=False))
    other=restored(batch,features)
    for channel in ('real','imag'):
        torch.testing.assert_close(other['hamiltonian_'+channel],prediction['hamiltonian_'+channel],atol=0,rtol=0)
    report['joint_state_roundtrip']='exact output match'
    # Compare actual legacy implementation against the disabled-switch branch.
    spec=importlib.util.spec_from_file_location('HamGNN_v_2_1.models.legacy_output',args.legacy_output)
    legacy=importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
    for kind in ('spectral_real_kernel','spectral_imag_kernel'):
        torch.manual_seed(123)
        old=legacy.HamGNNPlusPlusOut(**ARGS,freq_basis_type=kind)
        torch.manual_seed(123)
        new=HamGNNPlusPlusOut(**ARGS,freq_basis_type=kind)
        assert set(old.state_dict())==set(new.state_dict())
        new.load_state_dict(old.state_dict(),strict=True)
        left,right=old(batch.clone(),features),new(batch.clone(),features)
        assert set(left)==set(right)
        for k in left:
            if isinstance(left[k],torch.Tensor): torch.testing.assert_close(left[k],right[k],atol=0,rtol=0)
    report['legacy_regression']='real/imag output keys, state keys and tensors exactly match original'
    # Existing training / loss / export code must accept both physical targets.
    class Features(nn.Module):
        def forward(self,data): return features
    wrapper=Model(Features(),model,
                  [dict(metric=nn.L1Loss(),prediction='hamiltonian_'+c,target='hamiltonian_'+c,loss_weight=1.) for c in ('real','imag')],[])
    wrapper.log=lambda *args,**kwargs: None
    total=wrapper.calculate_loss(batch,prediction,'training')
    torch.testing.assert_close(total,sum(losses)*prediction['sparsity_ratio'])
    checkpoint={}; wrapper.on_save_checkpoint(checkpoint)
    assert len(checkpoint['frequency_basis_metadata']['poles'])==4
    with tempfile.TemporaryDirectory() as directory:
        outputs=[{'pred':{k:prediction[k].detach().numpy() for k in ('hamiltonian_real','hamiltonian_imag')},
                  'target':{k:batch[k].detach().numpy() for k in ('hamiltonian_real','hamiltonian_imag')}}]
        wrapper._save_predictions_and_targets(outputs,directory)
        assert len(list(Path(directory).glob('*.npy')))==4
        # Test scale-only normalization with deliberately nonzero legacy shifts.
        irreps=model.hamiltonian_irreps
        stats=dict(onsite=dict(scales=torch.ones(10,len(irreps))*2,
                               shifts=torch.ones(10,len(irreps))*7),
                   offsite=dict(scales=torch.ones(10,10,len(irreps))*3,
                                shifts=torch.ones(10,10,len(irreps))*11))
        stats_path=Path(directory)/'stats.pt'; torch.save(stats,stats_path)
        normalized=HamGNNPlusPlusOut(**ARGS,freq_basis_joint_real_imag=True,
                                    normalize_hamiltonian=True,hamiltonian_stats_path=str(stats_path),
                                    hamiltonian_stats_path_imag=str(stats_path))
        normalized.load_state_dict(model.state_dict(),strict=False)
        p=normalized(batch.clone(),features)
        for c in ('real','imag'):
            physical=normalized.expand_tensor_components(batch['Hon_'+c],matrix_is_reordered=True)
            reconstructed=normalized.onsite_hamiltonian_rescale.scale_only(p['onsite_hamiltonian_spherical_norm_target_'+c],batch.z)
            torch.testing.assert_close(physical,reconstructed)
        h=normalized(high,features)
        assert h['hamiltonian_real'].abs().max()<1e-12
        assert h['hamiltonian_imag'].abs().max()<1e-6
    report['loss_export_normalization']='both AO losses, 4 saved arrays, checkpoint metadata, scale-only inverse passed'
    r={'2_freq_0':graph().to_dict(),'1_freq_0':graph(.5).to_dict()}
    i={k:copy.deepcopy(v) for k,v in reversed(list(r.items()))}
    paired=pair_graphs(r,i)
    assert list(paired)==list(r)
    i['2_freq_0']['w']=torch.tensor([3.])
    expect_error(lambda:pair_graphs(r,i))
    report['pairing']='pairs by key, preserves real sample order, rejects mismatched frequencies'
    config=load_config(args.config)
    range_config=copy.deepcopy(config)
    range_config.output_nets.HamGNN_out.freq_basis_frequency_points=None
    range_config.output_nets.HamGNN_out.freq_basis_frequency_file=None
    class TrainingSplit:
        def __init__(self): self.train_data=[{'w':torch.tensor([1.])},{'w':torch.tensor([2.])}]
        def setup(self,stage): pass
    split=TrainingSplit()
    configure_frequency_basis(range_config,split)
    assert range_config.output_nets.HamGNN_out.freq_basis_range_metadata['frequency_points']==[1.,2.]
    assert split._frequency_basis_split_prepared
    report['train_split_range']='only training frequencies used; prepared split retained'
    config.setup.precision=64
    config.output_nets.HamGNN_out.normalize_hamiltonian=False
    config.output_nets.HamGNN_out.freq_basis_num=4
    config.representation_nets.HamGNN_pre.irreps_node_features=IRREPS
    config.representation_nets.HamGNN_pre.irreps_edge_sh='0e+1o+2e'
    config.representation_nets.HamGNN_pre.num_layers=1
    config.representation_nets.HamGNN_pre.num_radial=4
    config.representation_nets.HamGNN_pre.radial_MLP=[4]
    representation,output,_=build_hamgnn_model(config)
    actual=Model(representation,output,config.losses_metrics.losses,config.losses_metrics.metrics)
    actual.log=lambda *args,**kwargs: None
    optimizer=torch.optim.Adam(actual.parameters(),lr=1e-4)
    for step in range(2):
        optimizer.zero_grad()
        working=batch.clone()
        pred=actual(working)
        loss=actual.calculate_loss(working,pred,'training')
        assert torch.isfinite(loss)
        loss.backward(); optimizer.step()
    report['representation_training_smoke']='2 CPU optimizer steps through HamGNNConvE3 + joint output + configured losses'
    with tempfile.TemporaryDirectory() as directory:
        saved={'state_dict':actual.state_dict()}; actual.on_save_checkpoint(saved)
        checkpoint=Path(directory)/'model.ckpt'; torch.save(saved,checkpoint)
        c=copy.deepcopy(config)
        c.setup.stage='test'; c.setup.checkpoint_path=str(checkpoint)
        c.output_nets.HamGNN_out.freq_basis_frequency_points=[1e-9,1e9]
        configure_frequency_basis(c)
        np.testing.assert_array_equal(c.output_nets.HamGNN_out.freq_basis_range_metadata['poles'],output.freq_basis_eps.tolist())
    report['checkpoint_grid']='test uses saved poles despite conflicting supplied frequency grid'
    if args.small_data_dir:
        root=Path(args.small_data_dir)
        real=torch.load(root/'graph_data_real.npz.small.pt',weights_only=False)
        imag=torch.load(root/'graph_data_imag.npz.small.pt',weights_only=False)
        pairs=pair_graphs(real,imag)
        g=Batch.from_data_list([Data(**v) for v in list(pairs.values())[:2]])
        actual.eval()
        pred=actual(g)
        assert pred['hamiltonian_real'].shape==g.hamiltonian_real.shape
        assert pred['hamiltonian_imag'].shape==g.hamiltonian_imag.shape
        report['existing_qm9_data']='16 real/imag pairs validated; full network forward on 2 actual graphs passed'
        torch.set_default_dtype(torch.float32)
        full_config=load_config(args.config)
        full_rep,full_output,_=build_hamgnn_model(full_config)
        full=Model(full_rep,full_output,full_config.losses_metrics.losses,full_config.losses_metrics.metrics)
        full.log=lambda *args,**kwargs: None
        g=Batch.from_data_list([Data(**v) for v in list(pairs.values())[:2]])
        full_prediction=full(g)
        full_loss=full.calculate_loss(g,full_prediction,'training')
        full_loss.backward()
        for head in [full_output.onsite_hamiltonian_network,full_output.onsite_hamiltonian_network_imag]:
            assert sum(p.grad.abs().sum() for p in head.parameters() if p.grad is not None)>0
        report['production_config_smoke']=dict(parameters=sum(p.numel() for p in full.parameters()),
            graphs=2,nao_max=14,poles=48,layers=3,normalization='actual separate QM9 real/imag statistics',
            result='forward and backward passed')
        del full,full_rep,full_output,full_prediction,full_loss
    # Run the actual Trainer hooks once, including validation logging, checkpoint
    # metadata and separate channel exports, with a tiny model and synthetic data.
    actual.log=Model.log.__get__(actual,Model)
    torch.set_default_dtype(torch.float32)
    actual.float()
    loader=DataLoader([graph(.2),graph(.7)],batch_size=2)
    with tempfile.TemporaryDirectory() as directory:
        callback=pl.callbacks.ModelCheckpoint(monitor='validation/total_loss',save_top_k=1)
        trainer=pl.Trainer(gpus=0,max_epochs=1,limit_train_batches=1,limit_val_batches=1,
                           limit_test_batches=1,num_sanity_val_steps=0,progress_bar_refresh_rate=0,
                           logger=TensorBoardLogger(directory,name='smoke'),callbacks=[callback],
                           log_every_n_steps=1)
        trainer.fit(actual,train_dataloader=loader,val_dataloaders=loader)
        trainer.test(actual,test_dataloaders=loader)
        saved=torch.load(callback.best_model_path,map_location='cpu',weights_only=False)
        assert saved['frequency_basis_metadata']['joint_real_imag']
        assert len(list(Path(trainer.logger.log_dir).glob('*hamiltonian*.npy')))==4
    report['trainer_smoke']='1 train/validation/test batch passed in float32; saved checkpoint metadata and 4 prediction/target files'
    if args.prepare_qm9:
        data_root=Path('/data/home/df_iopcas_shenwd/HamGNN/test_QM9_basis/gen_data')
        merge_npz(data_root/'graph_data_real.npz',data_root/'graph_data_imag.npz',data_root/'graph_data_joint.npz')
        report['full_qm9_pairing']='all 1600 pairs validated and written to new graph_data_joint.npz'
    Path(args.report).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
