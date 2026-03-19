import os
from distutils.file_util import move_file

import torch
import numpy as np
from PIL import Image
from torch import nn

from Fusion.utils import R_loss, P_loss, Fusionloss
from Module.model import BiRGenerator
from Tools.saver import Saver

from dataset.RegDataset import RegData, TestData, imsave


import argparse


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MSRS_WRAP_ROOT = os.path.abspath(
    os.path.join(SCRIPT_DIR, '..', 'Datasets', 'MSRS-wrap')
)


class TrainRegFusionOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # data loader related
        self.parser.add_argument('--dataroot', type=str, default=DEFAULT_MSRS_WRAP_ROOT,
                                 help='dataset root that contains ir/ and vi/')
        self.parser.add_argument('--phase', type=str, default='train', help='phase for dataloading')
        self.parser.add_argument('--batch_size', type=int, default=1, help='batch size')
        self.parser.add_argument('--nThreads', type=int, default=8, help='# of threads for data loader')

        # ouptput related
        self.parser.add_argument('--name', type=str, default='FS_MSRS_wrap', help='folder name to save outputs')
        self.parser.add_argument('--display_dir', type=str, default=os.path.join(SCRIPT_DIR, 'logs'),
                                 help='path for saving display results')
        self.parser.add_argument('--result_dir', type=str, default=os.path.join(SCRIPT_DIR, 'results'),
                                 help='path for saving result images and models')
        self.parser.add_argument('--display_freq', type=int, default=50, help='freq (iteration) of display')
        self.parser.add_argument('--img_save_freq', type=int, default=500, help='freq (epoch) of saving images')
        self.parser.add_argument('--model_save_freq', type=int, default=50, help='freq (epoch) of saving models')
        self.parser.add_argument('--no_display_img', action='store_true', help='specified if no dispaly')

        # training related
        self.parser.add_argument('--lr_policy', type=str, default='lambda', help='type of learn rate decay')
        self.parser.add_argument('--n_ep', type=int, default=20, help='number of epochs')  # 400 * d_iter
        self.parser.add_argument('--n_ep_decay', type=int, default=1600,
                                 help='epoch start decay learning rate, set -1 if no decay')  # 200 * d_iter
        self.parser.add_argument('--resume', type=str, default=os.path.join(SCRIPT_DIR, 'checkpoint', 'RegFusion.pth'),
                                 help='specified the dir of saved models for resume the training')
        self.parser.add_argument('--fusion_weights', type=str,
                                 default=os.path.join(SCRIPT_DIR, 'Fusion', 'weights', 'epoch_180.pth'),
                                 help='path to pretrained fusion weights')
        self.parser.add_argument('--no_pretrained', action='store_true',
                                 help='disable loading pretrained weights for registration and fusion')
        self.parser.add_argument('--gpu', type=int, default=0, help='gpu (used when --gpu_ids is empty)')
        self.parser.add_argument('--gpu_ids', type=str, default='',
                                 help='comma-separated gpu ids for DataParallel, e.g. "0,1"')
        self.parser.add_argument('--stage', type=str, default='FS', help='reg&fus (RF) or fus&seg (FS)')

        # validation related
        self.parser.add_argument('--dataroot_val', type=str, default=DEFAULT_MSRS_WRAP_ROOT,
                                 help="validation root (expects irWarp/ and vi/)")
        self.parser.add_argument('--val_ir_dir', type=str, default='',
                                 help='override validation IR folder (irWarp)')
        self.parser.add_argument('--val_vi_dir', type=str, default='',
                                 help='override validation VI folder (vi)')
        self.parser.add_argument('--val_interval', type=int, default=1,
                                 help='run validation every N epochs (0 to disable)')

    def parse(self):
        self.opt = self.parser.parse_args()
        self.opt.dataroot = os.path.abspath(self.opt.dataroot)
        self.opt.dataroot_val = os.path.abspath(self.opt.dataroot_val)
        self.opt.display_dir = os.path.abspath(self.opt.display_dir)
        self.opt.result_dir = os.path.abspath(self.opt.result_dir)
        self.opt.resume = os.path.abspath(self.opt.resume)
        self.opt.fusion_weights = os.path.abspath(self.opt.fusion_weights)
        self.opt.val_ir_dir = normalize_optional_path(self.opt.val_ir_dir)
        self.opt.val_vi_dir = normalize_optional_path(self.opt.val_vi_dir)
        args = vars(self.opt)
        print('\n--- load options ---')
        for name, value in sorted(args.items()):
            print('%s: %s' % (str(name), str(value)))
        return self.opt


def jointTrain():
    pass


def parse_gpu_ids(gpu_ids_str):
    if gpu_ids_str is None:
        return []
    gpu_ids_str = gpu_ids_str.strip()
    if not gpu_ids_str:
        return []
    return [int(x) for x in gpu_ids_str.split(',') if x.strip() != '']


def normalize_optional_path(path):
    if path is None:
        return None
    path = path.strip()
    if not path:
        return None
    return os.path.abspath(path)


def resolve_dataset_root(dataset_root):
    dataset_root = os.path.abspath(dataset_root)
    missing = [
        subdir for subdir in ('ir', 'vi')
        if not os.path.isdir(os.path.join(dataset_root, subdir))
    ]
    if missing:
        raise FileNotFoundError(
            f"Dataset root {dataset_root} is missing required folders: {', '.join(missing)}"
        )
    return dataset_root


def resolve_validation_dirs(opts):
    val_root = os.path.abspath(opts.dataroot_val or opts.dataroot)
    val_ir_dir = opts.val_ir_dir or os.path.join(val_root, 'irWarp')
    val_vi_dir = opts.val_vi_dir or os.path.join(val_root, 'vi')
    return val_ir_dir, val_vi_dir


def ensure_pretrained_paths(opts):
    if opts.no_pretrained:
        return

    missing_files = []
    for required_file in (opts.resume, opts.fusion_weights):
        if not os.path.isfile(required_file):
            missing_files.append(required_file)

    if missing_files:
        raise FileNotFoundError(
            'Missing pretrained weights:\n' + '\n'.join(missing_files)
        )


def RGB2YCrCb(input_im):
    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    R = im_flat[:, 0]
    G = im_flat[:, 1]
    B = im_flat[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = torch.unsqueeze(Y, 1)
    Cr = torch.unsqueeze(Cr, 1)
    Cb = torch.unsqueeze(Cb, 1)
    temp = torch.cat((Y, Cr, Cb), dim=1).to(input_im.device)
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out


def YCrCb2RGB(input_im):
    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]],
        device=input_im.device,
    )
    bias = torch.tensor([0.0 / 255, -0.5, -0.5], device=input_im.device)
    temp = (im_flat + bias).mm(mat)
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out


def fuse_with_net(net, ir, vi_tensor):
    ir = ir[:, 0:1]
    viYCrCb = RGB2YCrCb(vi_tensor)
    visY = viYCrCb[:, :1]
    VisL, VisR, _ = net(visY)
    IrL, IrR, _ = net(ir)
    Lmax = torch.max(VisL, IrL)
    Rmax = torch.max(VisR, IrR)
    FuseY = Lmax * Rmax
    return FuseY


def get_fuse_image(fuseY, vi_tensor):
    viYCrCb = RGB2YCrCb(vi_tensor)
    fusionImage_ycrcb = torch.cat(
        (fuseY, viYCrCb[:, 1:2, :, :], viYCrCb[:, 2:, :, :]),
        dim=1,
    )
    fusionResult_RGB = YCrCb2RGB(fusionImage_ycrcb)
    ones = torch.ones_like(fusionResult_RGB)
    zeros = torch.zeros_like(fusionResult_RGB)
    fusionResult_RGB = torch.where(fusionResult_RGB > ones, ones, fusionResult_RGB)
    fusionResult_RGB = torch.where(fusionResult_RGB < zeros, zeros, fusionResult_RGB)
    fused_image = fusionResult_RGB.cpu().numpy()
    fused_image = fused_image.transpose((0, 2, 3, 1))
    fused_image = (fused_image - np.min(fused_image)) / (
        np.max(fused_image) - np.min(fused_image)
    )
    fused_image = np.uint8(255.0 * fused_image)
    return fused_image


def save_fused_images(fused_image, name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    if isinstance(name, (list, tuple)):
        name = name[0]
    if isinstance(fused_image, torch.Tensor):
        fused_image = fused_image.detach().cpu().numpy()
    if fused_image.ndim == 4:
        fused_image = fused_image[0]
    if fused_image.shape[0] == 3:
        fused_image = np.transpose(fused_image, (1, 2, 0))
    if fused_image.dtype != np.uint8:
        fused_image = np.clip(fused_image, 0, 1) * 255
        fused_image = fused_image.astype(np.uint8)
    image = Image.fromarray(fused_image)
    save_path = os.path.join(save_dir, name if name.endswith('.png') else name + '.png')
    image.save(save_path)


def run_validation(opts, model, net, ep):
    val_ir_dir, val_vi_dir = resolve_validation_dirs(opts)
    if not os.path.isdir(val_ir_dir) or not os.path.isdir(val_vi_dir):
        print(f"===> Skipping validation: missing {val_ir_dir} or {val_vi_dir}")
        return

    save_root = os.path.join(opts.result_dir, opts.name, 'val', f'epoch_{ep:04d}')
    reg_save_dir = os.path.join(save_root, 'registration')
    fusion_save_dir = os.path.join(save_root, 'registrationfusion')
    os.makedirs(reg_save_dir, exist_ok=True)
    os.makedirs(fusion_save_dir, exist_ok=True)

    val_dataset = TestData(val_ir_dir, val_vi_dir)
    was_train_model = model.training
    was_train_net = net.training
    model.eval()
    net.eval()
    primary_gpu = getattr(opts, 'primary_gpu', opts.gpu)
    device = torch.device(f"cuda:{primary_gpu}") if torch.cuda.is_available() else torch.device("cpu")
    with torch.no_grad():
        for ir, vi, name in val_dataset:
            ir_tensor = ir.to(device)
            vi_tensor = vi.to(device)
            results_reg = model.registration_forward(ir_tensor, vi_tensor)
            imsave(results_reg, os.path.join(reg_save_dir, name))
            fuseY = fuse_with_net(net, results_reg, vi_tensor)
            fused_image = get_fuse_image(fuseY, vi_tensor)
            save_fused_images(fused_image, name, fusion_save_dir)
    if was_train_model:
        model.train()
    if was_train_net:
        net.train()


def trainRegFusion(opts):
    print("===> Loading datasets")
    opts.dataroot = resolve_dataset_root(opts.dataroot)
    opts.dataroot_val = os.path.abspath(opts.dataroot_val)
    ensure_pretrained_paths(opts)
    gpu_ids = parse_gpu_ids(opts.gpu_ids)
    if gpu_ids:
        primary_gpu = gpu_ids[0]
    else:
        primary_gpu = opts.gpu
        gpu_ids = [primary_gpu]

    if torch.cuda.is_available():
        torch.cuda.set_device(primary_gpu)
        device = torch.device(f"cuda:{primary_gpu}")
    else:
        device = torch.device("cpu")
        gpu_ids = []
        primary_gpu = None

    opts.primary_gpu = primary_gpu
    opts.gpu_ids_list = gpu_ids

    model = BiRGenerator()
    if not opts.no_pretrained:
        model.resume(opts.resume, map_location=device)
    model = model.to(device)
    model.eval()

    from Fusion.net.net import net
    net = net().to(device)
    if not opts.no_pretrained:
        net.load_state_dict(torch.load(opts.fusion_weights, map_location=device))

    if device.type == "cuda" and len(gpu_ids) > 1:
        model.enCodeDeCode = nn.DataParallel(model.enCodeDeCode, device_ids=gpu_ids)
        model.dual_discrim = nn.DataParallel(model.dual_discrim, device_ids=gpu_ids)
        net = nn.DataParallel(net, device_ids=gpu_ids)

    dataset = RegData(opts)
    saver = Saver(opts)
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=opts.batch_size, shuffle=True, num_workers=opts.nThreads)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for ep in range(0, opts.n_ep):

        for it, (image_ir, image_vi, image_ir_warp, image_vi_warp, deformation) in enumerate(train_loader):
            # input data
            image_ir = image_ir.to(device).detach()
            image_vi = image_vi.to(device).detach()
            image_ir_warp = image_ir_warp.to(device).detach()
            image_vi_warp = image_vi_warp.to(device).detach()
            deformation = deformation.to(device).detach()
            if len(image_ir.shape) > 4:
                image_ir = image_ir.squeeze(1)
                image_vi = image_vi.squeeze(1)
                image_ir_warp = image_ir_warp.squeeze(1)
                image_vi_warp = image_vi_warp.squeeze(1)
                deformation = deformation.squeeze(1)

            model.image_ir_RGB = image_ir
            model.image_vi_RGB = image_vi
            model.image_ir_warp_RGB = image_ir_warp
            model.image_vi_warp_RGB = image_vi_warp
            model.disp = deformation

            model.DM_opt.zero_grad()
            model.train()
            model.BiDirectGeneration()

            loss_Reg_T, loss_reg_img, loss_reg_field, loss_border_re, loss_adv = trainAdvReg(
                image_ir, image_vi, model
            )

            lossFusion = trainDecFusion(image_vi, model, net)

            loss = loss_Reg_T + lossFusion

            print(
                "epoch %d/%d iter %d/%d | lossreg: %.6f (img: %.6f, field: %.6f, border: %.6f, adv: %.6f), lossFusion: %.6f"
                % (
                    ep + 1,
                    opts.n_ep,
                    it + 1,
                    len(train_loader),
                    loss_Reg_T.detach().item(),
                    loss_reg_img.detach().item(),
                    loss_reg_field.detach().item(),
                    loss_border_re.detach().item(),
                    loss_adv.detach().item(),
                    lossFusion.detach().item(),
                )
            )

            optimizer.zero_grad()
            loss.backward(retain_graph=True)  # 只调用一次
            optimizer.step()

            nn.utils.clip_grad_norm_(model.enCodeDeCode.parameters(), 5)
            model.DM_opt.step()

        if opts.val_interval > 0 and (ep + 1) % opts.val_interval == 0:
            run_validation(opts, model, net, ep + 1)

    saver.write_model(ep, opts.n_ep, model)
    net_state = net.module.state_dict() if isinstance(net, nn.DataParallel) else net.state_dict()
    torch.save(net_state, os.path.join(SCRIPT_DIR, 'Fusion', 'weights', 'epoch.pth'))


def trainDecFusion(image_vi, model, net):
    visY = model.image_vi_Reg_Y
    device = visY.device
    vis = image_vi.to(device)
    ir = model.image_ir_Y.to(device)
    L1, R1, X1 = net(visY)
    L2, R2, X2 = net(ir)
    R = torch.max(R1, R2)
    L = torch.max(L1, L2)
    fusion_imageY = R * L
    loss2 = R_loss(L1, R1, vis, X1)
    loss3 = P_loss(vis, X1)
    loss4 = R_loss(L2, R2, ir, X2)
    loss5 = P_loss(ir, X2)
    fusionLosss = Fusionloss()
    loss_fusion = fusionLosss(
        visY, ir, fusion_imageY
    )
    lossFusion = loss2 * 1 + loss3 * 500 + loss4 * 1 + loss5 * 500 + loss_fusion[0]
    return lossFusion


def trainAdvReg(image_ir, image_vi, model):
    # ==== 判别器训练 ====
    for _ in range(2):
        model.trainDiscriminator(image_ir, image_vi)
    D_fake = model.dual_discrim(model.image_ir_Reg_RGB.detach(), model.image_vi_RGB)
    loss_adv = -torch.mean(D_fake)
    loss_reg_img = model.imgloss(model.image_ir_warp_RGB, model.image_ir_warp_fake_RGB,
                                 model.goodmask) + model.imgloss(
        model.image_ir_Reg_RGB, model.image_ir_RGB, model.goodmask * model.goodmask_inverse) + \
                   model.imgloss(model.image_vi_warp_RGB, model.image_vi_warp_fake_RGB,
                                 model.goodmask) + model.imgloss(
        model.image_vi_Reg_RGB, model.image_vi_RGB, model.goodmask * model.goodmask_inverse)
    loss_reg_field = model.weightfiledloss(model.image_ir_warp_RGB, model.image_vi_warp_fake_RGB,
                                           model.deformation_1['vis2ir']) + \
                     model.weightfiledloss(model.image_vi_warp_RGB, model.image_ir_warp_fake_RGB,
                                           model.deformation_2['ir2vis'])
    loss_border_re = 0.1 * model.border_suppression(model.image_ir_Reg_RGB,
                                                    model.goodmask_inverse) + 0.1 * model.border_suppression(
        model.image_vi_Reg_RGB, model.goodmask_inverse) + \
                     model.border_suppression(model.image_ir_warp_fake_RGB,
                                              model.goodmask) + model.border_suppression(
        model.image_vi_warp_fake_RGB, model.goodmask)
    loss_Reg_T = loss_reg_img * 10 + loss_reg_field + loss_border_re + loss_adv
    return loss_Reg_T, loss_reg_img, loss_reg_field, loss_border_re, loss_adv


pass

if __name__ == '__main__':
    parser = TrainRegFusionOptions()
    opts = parser.parse()
    trainRegFusion(opts)
