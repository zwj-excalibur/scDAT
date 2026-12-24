from functools import partial
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from . import lr_schedule
from .losses import BNMLoss, CenterLoss, DifferenceLoss, SemantUseSourceCenter, SIMSELoss, VATLoss
from .model import SharedFeatureExtractor, SharedFeatureReconstructor, AdversarialNetwork, LabelPredictor


def panc8_config(num_iterations=6000):
    return SimpleNamespace(
        batch_size=50,
        embedding_size=100,
        num_tokens=500,
        hide_units=256,
        nhead=4,
        num_tran_layers=2,
        num_iterations=num_iterations,
        epoch_T1=500,
        epoch_T2=1500,
        DA_coeff=1.0,
        BNM_coeff=0.1,
        alpha=0.1,
        centerloss_coeff=0.1,
        xi=10.0,
        eps=1.0,
        ip=1,
        cell_th=20,
        device=None,
        
    )



class ScDAT:
    def __init__(self, args, X, source, source_labels):
        self.args = args
        self.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_dim = X.shape[1]
        y = torch.as_tensor(source_labels, dtype=torch.long)
        self.source_class_count = int(y.max()) + 1
        weights = 1 / (1 - 0.9999 ** np.bincount(source_labels))
        self.per_cls_weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=self.device)
        def batches(*items):
            return DataLoader(TensorDataset(*items), batch_size=args.batch_size, shuffle=True, drop_last=True)
        self.source_loader = batches(torch.from_numpy(X[source]), nn.functional.one_hot(y))
        self.target_loader = batches(torch.from_numpy(X[~source]))
        out_features = args.embedding_size
        self.source_feature_extractor = SharedFeatureExtractor(in_features=self.input_dim,
                                                               out_features=out_features,
                                                               nhead=args.nhead,
                                                               num_layers=args.num_tran_layers,
                                                               num_token=args.num_tokens,
                                                               dropout=0.1,
                                                               dim_feedforward=args.hide_units,
                                                               norm_layer=partial(nn.LayerNorm, eps=1e-6)) \
            .to(self.device)
        self.target_feature_extractor = SharedFeatureExtractor(in_features=self.input_dim,
                                                               out_features=out_features,
                                                               nhead=args.nhead,
                                                               num_layers=args.num_tran_layers,
                                                               num_token=args.num_tokens,
                                                               dropout=0.1,
                                                               dim_feedforward=args.hide_units,
                                                               norm_layer=partial(nn.LayerNorm, eps=1e-6)) \
            .to(self.device)
        self.shared_feature_extractor = SharedFeatureExtractor(in_features=self.input_dim,
                                                               out_features=out_features,
                                                               nhead=args.nhead,
                                                               num_layers=args.num_tran_layers,
                                                               num_token=args.num_tokens,
                                                               dropout=0.1,
                                                               dim_feedforward=args.hide_units,
                                                               norm_layer=partial(nn.LayerNorm, eps=1e-6)) \
            .to(self.device)
        self.shared_reconstructor = SharedFeatureReconstructor(in_features=out_features,
                                                               out_feature=self.input_dim,
                                                               hidden_size=args.hide_units).to(self.device)
        self.ad_net = AdversarialNetwork(self.shared_feature_extractor.output_num(), 1024).to(self.device)
        self.label_predictor = LabelPredictor(self.shared_feature_extractor.output_num(),
                                              self.source_class_count).to(self.device)
        self.total_model = nn.Sequential(self.shared_feature_extractor, self.label_predictor)

    def training(self, on_step=None):
        center_loss_fn = CenterLoss(num_classes=self.source_class_count, feat_dim=self.args.embedding_size,
                                    device=self.device)
        diff_loss_fn = DifferenceLoss()
        vat_loss_fn = VATLoss(xi=self.args.xi, eps=self.args.eps, ip=self.args.ip)
        BNM_loss_fn = BNMLoss()
        semant_loss_fn = SemantUseSourceCenter(self.source_class_count, 0.7, self.args.cell_th, device=self.device)
        BCE_loss_fn = torch.nn.BCELoss()

        optimizer_centloss = torch.optim.SGD([{'params':    center_loss_fn.parameters()}], lr=0.5)

        config_optimizer = {"lr_type": "inv", "lr_param": {"lr": 0.001, "gamma": 0.001, "power": 0.75}}
        parameter_list = self.source_feature_extractor.get_parameters() + \
                         self.target_feature_extractor.get_parameters() + \
                         self.shared_feature_extractor.get_parameters() + \
                         self.shared_reconstructor.get_parameters() + \
                         self.ad_net.get_parameters() + \
                         self.label_predictor.get_parameters()
        optimizer = torch.optim.SGD(parameter_list, lr=1e-2, weight_decay=5e-4, momentum=0.9, nesterov=True)
        schedule_param = config_optimizer["lr_param"]
        lr_scheduler = lr_schedule.schedule_dict[config_optimizer["lr_type"]]

        history = []
        len_train_source = len(self.source_loader)
        len_train_target = len(self.target_loader)
        epoch_global = 0.0


        t_global_centroid = torch.zeros(self.source_class_count, self.args.embedding_size).to(self.device)
        for epoch in range(self.args.num_iterations):

            self.source_feature_extractor.train(True)
            self.target_feature_extractor.train(True)
            self.shared_feature_extractor.train(True)
            self.shared_reconstructor.train(True)
            self.ad_net.train(True)
            self.label_predictor.train(True)

            optimizer = lr_scheduler(optimizer, epoch, **schedule_param)
            optimizer.zero_grad()
            optimizer_centloss.zero_grad()

            if epoch % len_train_source == 0:
                iter_source = iter(self.source_loader)
                epoch_global = epoch_global + 1
            if epoch % len_train_target == 0:
                iter_target = iter(self.target_loader)
            inputs_source, labels_source = iter_source.__next__()
            inputs_target, = next(iter_target)
            inputs_source = inputs_source.to(self.device)
            inputs_target = inputs_target.to(self.device)
            labels_source = labels_source.to(self.device)

            private_feature_source = self.source_feature_extractor(inputs_source)
            shared_feature_source = self.shared_feature_extractor(inputs_source)
            private_feature_target = self.target_feature_extractor(inputs_target)
            shared_feature_target = self.shared_feature_extractor(inputs_target)

            source_reconstruction = self.shared_reconstructor(torch.add(private_feature_source, shared_feature_source))
            target_reconstruction = self.shared_reconstructor(torch.add(private_feature_target, shared_feature_target))

            output_source = self.label_predictor(shared_feature_source)
            output_target = self.label_predictor(shared_feature_target)

            source_diff_loss = diff_loss_fn(shared_feature_source, private_feature_source)
            target_diff_loss = diff_loss_fn(shared_feature_target, private_feature_target)
            diff_loss = source_diff_loss + target_diff_loss

            source_reconstruction_loss = SIMSELoss()(source_reconstruction, inputs_source)
            target_reconstruction_loss = SIMSELoss()(target_reconstruction, inputs_target)
            reconstruction_loss = source_reconstruction_loss + target_reconstruction_loss

            vat_loss = vat_loss_fn(self.total_model, inputs_target)
            BNM_loss = BNM_loss_fn(output_target)

            domain_prob_discriminator_1_source = self.ad_net(shared_feature_source)
            domain_prob_discriminator_1_target = self.ad_net(shared_feature_target)
            domain_labels = torch.concat([torch.zeros(len(inputs_source)).to(self.device),
                                          torch.ones(len(inputs_target)).to(self.device)], axis=0)
            domain_predict = torch.concat([domain_prob_discriminator_1_source,
                                           domain_prob_discriminator_1_target], axis=0)
            domain_predict = domain_predict.reshape_as(domain_labels)
            adv_loss = BCE_loss_fn(domain_predict, domain_labels)

            classifier_loss = nn.CrossEntropyLoss(weight=self.per_cls_weights)(output_source,
                                                                               torch.max(labels_source, dim=1)[1])
            if epoch < self.args.epoch_T1:
                semantic_loss = torch.FloatTensor([0.0]).to(self.device)
                center_loss_src = torch.FloatTensor([0.0]).to(self.device)
            else:
                if epoch < self.args.epoch_T2:
                    anneal = (epoch - self.args.epoch_T1) / (self.args.epoch_T2 - self.args.epoch_T1)
                else:
                    anneal = 1
                targets_softmax_output = nn.Softmax(dim=1)(output_target)
                center_loss_src = center_loss_fn(shared_feature_source,
                                                 labels=torch.max(labels_source, dim=1)[1])
                s_global_centroid = center_loss_fn.centers
                semantic_loss, s_global_centroid, t_global_centroid = semant_loss_fn(s_global_centroid,
                                                                                     t_global_centroid,
                                                                                     shared_feature_source,
                                                                                     shared_feature_target,
                                                                                     torch.max(
                                                                                         labels_source,
                                                                                         dim=1)[1],
                                                                                     torch.max(
                                                                                         targets_softmax_output,
                                                                                         dim=1)[1])
                semantic_loss = anneal * semantic_loss
            if epoch <= self.args.epoch_T2:
                progress = epoch / self.args.epoch_T2  # args.num_iterations
            else:
                progress = 1
            lambd = 2 / (1 + np.exp(-10 * progress)) - 1

            total_loss = classifier_loss \
                         + lambd * self.args.DA_coeff * adv_loss \
                         + lambd * self.args.BNM_coeff * BNM_loss \
                         + lambd * self.args.alpha * vat_loss \
                         + lambd * 0.5 * diff_loss \
                         + lambd * 0.1 * reconstruction_loss \
                         + lambd * 0.1 * (semantic_loss+center_loss_src)

            history.append(dict(step=epoch+1, total=total_loss.item(),
                                classification=classifier_loss.item(), domain=adv_loss.item(),
                                reconstruction=reconstruction_loss.item(), separation=diff_loss.item(),
                                vat=vat_loss.item(), bnm=BNM_loss.item(), semantic=semantic_loss.item(),
                                center=center_loss_src.item()))
            if (epoch+1) % 20 == 0:
                print(f"Step {epoch+1}: loss {total_loss.item():.4f}", flush=True)
            total_loss.backward()
            optimizer.step()

            if self.args.centerloss_coeff > 0 and center_loss_src > 0:
                for param in center_loss_fn.parameters():
                    param.grad.data *= (1. / self.args.centerloss_coeff)
                optimizer_centloss.step()  # optimize the center in center loss
            if on_step is not None:
                on_step(epoch, history)
        return pd.DataFrame(history)
