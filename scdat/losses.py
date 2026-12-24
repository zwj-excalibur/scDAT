import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F



class BNMLoss(nn.Module):
    def __init__(self, **kwargs):
        super(BNMLoss, self).__init__(**kwargs)

    def forward(self, inputs):
        softmax_tgt = nn.Softmax(dim=1)(inputs)
        _, s_tgt, _ = torch.svd(softmax_tgt)
        return -torch.mean(s_tgt)



class SemantUseSourceCenter(nn.Module):
    def __init__(self, class_num, theta, cell_th, threshold=0.5, device='cpu'):
        super(SemantUseSourceCenter, self).__init__()
        self.class_num = class_num
        self.theta = theta
        self.cell_th = cell_th
        self.device = device

    def forward(self, s_global_centroid, t_global_centroid, s_feature, t_feature, y_s, y_t):
        n, d = s_feature.shape

        s_labels, t_labels = y_s, y_t
        if t_labels.numel() == 0:
            semantic_loss = torch.FloatTensor([0.0]).to(self.device)
            return semantic_loss, s_global_centroid.detach(), t_global_centroid.detach()

        ones = torch.ones_like(s_labels, dtype=torch.float)
        zeros = torch.zeros(self.class_num).to(self.device)
        s_n_classes = zeros.scatter_add(0, s_labels, ones)  # sum the cells in each cell types
        ones = torch.ones_like(t_labels, dtype=torch.float)
        t_n_classes = zeros.scatter_add(0, t_labels, ones)

        ones = torch.ones_like(s_n_classes)
        s_n_classes = torch.max(s_n_classes, ones)
        t_n_classes = torch.max(t_n_classes, ones)

        zeros = torch.zeros(self.class_num, d).to(self.device)
        s_sum_feature = zeros.scatter_add(0, torch.transpose(s_labels.repeat(d, 1), 1, 0), s_feature)

        t_sum_feature = zeros.scatter_add(0, torch.transpose(t_labels.repeat(d, 1), 1, 0), t_feature)
        current_s_centroid = torch.div(s_sum_feature, s_n_classes.view(self.class_num, 1))
        current_t_centroid = torch.div(t_sum_feature, t_n_classes.view(self.class_num, 1))

        current_s_centroid[s_n_classes < self.cell_th,] = s_global_centroid[s_n_classes < self.cell_th,]
        current_t_centroid[t_n_classes < self.cell_th,] = t_global_centroid[t_n_classes < self.cell_th,]

        s_centroid = s_global_centroid  # theta * s_global_centroid + (1-theta) * current_s_centroid
        t_centroid = self.theta * t_global_centroid + (
                1 - self.theta) * current_t_centroid  # theta = 0.7 indicate conservative update
        semantic_loss = nn.MSELoss()(s_centroid, t_centroid)
        s_global_centroid = s_centroid.detach()
        t_global_centroid = t_centroid.detach()

        return semantic_loss, s_global_centroid, t_global_centroid



class CenterLoss(nn.Module):
    """Center loss.

    Reference:
    Wen et al. A Discriminative Feature Learning Approach for Deep Face Recognition. ECCV 2016.

    Args:
        num_classes (int): number of classes.
        feat_dim (int): feature dimension.
    """

    def __init__(self, num_classes=10, feat_dim=2, device='cpu'):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim).to(device))

    def forward(self, x, labels):
        """
        Args:
            x: feature matrix with shape (batch_size, feat_dim).
            labels: ground truth labels with shape (batch_size).
        """
        batch_size = x.size(0)
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                  torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat.addmm_(x, self.centers.t(), beta=1, alpha=-2)

        classes = torch.arange(self.num_classes).long()
        classes = classes.to(self.device)
        labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels.eq(classes.expand(batch_size, self.num_classes))

        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss



class DifferenceLoss(nn.Module):
    def __init__(self, **kwargs):
        super(DifferenceLoss, self).__init__(**kwargs)

    def forward(self, private_samples, shared_samples):
        assert private_samples.shape == shared_samples.shape
        batch_size = private_samples.size(0)
        private_samples = private_samples.view(batch_size, -1)
        shared_samples = shared_samples.view(batch_size, -1)
        private_samples_l2_norm = torch.norm(private_samples, p=2, dim=1, keepdim=True).detach()
        private_samples_l2 = private_samples.div(private_samples_l2_norm.expand_as(private_samples) + 1e-6)
        shared_samples_l2_norm = torch.norm(shared_samples, p=2, dim=1, keepdim=True).detach()
        shared_samples_l2 = shared_samples.div(shared_samples_l2_norm.expand_as(shared_samples) + 1e-6)
        diff_loss = torch.mean((private_samples_l2.t().mm(shared_samples_l2)).pow(2))
        return diff_loss


class SIMSELoss(nn.Module):
    def __init__(self, **kwargs):
        super(SIMSELoss, self).__init__(**kwargs)

    def forward(self, input_1, input_2, sample_weight=None):
        assert input_1.dtype == input_2.dtype
        mse = torch.nn.functional.mse_loss(input_1, input_2)
        diffs = input_1.add(input_2.negative())
        n = torch.numel(diffs.data)
        si = torch.divide(diffs.sum().pow(2), n ** 2)
        return mse - si




@contextlib.contextmanager
def _disable_tracking_bn_stats(model):
    def switch_attr(m):
        if hasattr(m, 'track_running_stats'):
            m.track_running_stats ^= True

    model.apply(switch_attr)
    yield
    model.apply(switch_attr)


def _l2_normalize(d):
    d_reshaped = d.view(d.shape[0], -1, *(1 for _ in range(d.dim() - 2)))
    d /= torch.norm(d_reshaped, dim=1, keepdim=True) + 1e-8
    return d


class VATLoss(nn.Module):

    def __init__(self, xi=10.0, eps=1.0, ip=1):
        """VAT loss
        :param xi: hyperparameter of VAT (default: 10.0)
        :param eps: hyperparameter of VAT (default: 1.0)
        :param ip: iteration times of computing adv noise (default: 1)
        """
        super(VATLoss, self).__init__()
        self.xi = xi
        self.eps = eps
        self.ip = ip

    def forward(self, model, x):
        with torch.no_grad():
            pred = F.softmax(model(x), dim=1)

        d = torch.rand(x.shape).sub(0.5).to(x.device)
        d = torch.nn.functional.normalize(d, p=2, dim=1)
        with _disable_tracking_bn_stats(model):
            for _ in range(self.ip):
                d.requires_grad_()
                pred_hat = model(x + self.xi * d)
                logp_hat = F.log_softmax(pred_hat, dim=1)
                adv_distance = F.kl_div(logp_hat, pred, reduction='batchmean')
                adv_distance.backward()
                d = torch.nn.functional.normalize(d.grad, p=2, dim=1)
                model.zero_grad()

            r_adv = d * self.eps
            pred_hat = model(x + r_adv)
            logp_hat = F.log_softmax(pred_hat, dim=1)
            lds = F.kl_div(logp_hat, pred, reduction='batchmean')

        return lds
