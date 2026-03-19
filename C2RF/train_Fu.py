import os
import torch
import torch.nn as nn
import kornia
from dataset import Fusion_Data
from options import TrainOptions
import torchvision
import torch.optim as optim
import scipy.io as scio
from modules.FusionNet import AE_Encoder, AE_Decoder,Fusion_layer
from modules.losses import *
from utils.utils import RGB2YCrCb, YCbCr2RGB


def parse_gpu_ids(opts):
    if opts.gpu_ids:
        gpu_ids = [int(i.strip()) for i in opts.gpu_ids.split(',') if i.strip()]
    else:
        gpu_ids = [opts.gpu]
    return gpu_ids


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def save_fusion_weights(save_dir, checkpoint_dir, encoder, decoder, fusion_net, iteration, include_fusion=True):
    os.makedirs(os.path.join(save_dir, 'weight'), exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    encoder = unwrap_model(encoder)
    decoder = unwrap_model(decoder)
    fusion_net = unwrap_model(fusion_net)

    if iteration is not None:
        torch.save(encoder.state_dict(),
                   os.path.join(save_dir, 'weight', 'Encoder_ep%d.pth' % iteration))
        torch.save(decoder.state_dict(),
                   os.path.join(save_dir, 'weight', 'Decoder_ep%d.pth' % iteration))
        if include_fusion:
            torch.save(fusion_net.state_dict(),
                       os.path.join(save_dir, 'weight', 'Fusion_layer_ep%d.pth' % iteration))

    torch.save(encoder.state_dict(), os.path.join(checkpoint_dir, 'Encoder.pth'))
    torch.save(decoder.state_dict(), os.path.join(checkpoint_dir, 'Decoder.pth'))
    if include_fusion:
        torch.save(fusion_net.state_dict(), os.path.join(checkpoint_dir, 'Fusion_layer.pth'))


def _save_preview(rows, save_path):
    preview = torch.cat(rows, dim=2).detach().cpu()
    torchvision.utils.save_image(preview, save_path, nrow=1)


def save_recon_preview(save_dir, iteration, img_name, ir, vi, vi_Cb, vi_Cr, img_recon_ir, img_recon_vi, max_images=4):
    ir_rgb = torch.cat([ir, ir, ir], dim=1)
    vi_rgb = YCbCr2RGB(vi, vi_Cb, vi_Cr)
    recon_ir_rgb = torch.cat([img_recon_ir, img_recon_ir, img_recon_ir], dim=1)
    recon_vi_rgb = YCbCr2RGB(img_recon_vi, vi_Cb, vi_Cr)

    rows = []
    for i in range(min(ir.shape[0], max_images)):
        row = torch.cat((
            ir_rgb[i:i + 1, ::],
            recon_ir_rgb[i:i + 1, ::],
            vi_rgb[i:i + 1, ::],
            recon_vi_rgb[i:i + 1, ::]), 3)
        rows.append(row)

    if rows:
        save_path = os.path.join(save_dir, 'recon', 'ep%04d_%s' % (iteration, img_name[0]))
        _save_preview(rows, save_path)
        print('Saved reconstruction preview:', save_path)


def save_fusion_preview(save_dir, iteration, img_name, ir, vi, vi_Cb, vi_Cr, img_fusion, max_images=4):
    ir_rgb = torch.cat([ir, ir, ir], dim=1)
    vi_rgb = YCbCr2RGB(vi, vi_Cb, vi_Cr)
    img_fusion_rgb = YCbCr2RGB(img_fusion, vi_Cb, vi_Cr)

    rows = []
    for i in range(min(ir.shape[0], max_images)):
        row = torch.cat((
            ir_rgb[i:i + 1, ::],
            vi_rgb[i:i + 1, ::],
            img_fusion_rgb[i:i + 1, ::]), 3)
        rows.append(row)

    if rows:
        save_path = os.path.join(save_dir, 'fu', 'ep%04d_%s' % (iteration, img_name[0]))
        _save_preview(rows, save_path)
        print('Saved fusion preview:', save_path)

if __name__ == '__main__':
    parser = TrainOptions()
    opts = parser.parse()

    # 1.modal
    is_cuda = torch.cuda.is_available()
    gpu_ids = parse_gpu_ids(opts)
    device = torch.device('cuda:%d' % gpu_ids[0] if is_cuda else 'cpu')
    if is_cuda:
        torch.cuda.set_device(gpu_ids[0])
    lr = 1e-4
    epochs = opts.n_ep_Fu
    epochs_gap = 50
    AE_Encoder = AE_Encoder().train()
    AE_Decoder = AE_Decoder().train()
    fusion_net = Fusion_layer().eval()
    if is_cuda:
        AE_Encoder = AE_Encoder.to(device)
        AE_Decoder = AE_Decoder.to(device)
        fusion_net = fusion_net.to(device)
        if len(gpu_ids) > 1:
            min_batch_size = 2 * len(gpu_ids)
            if opts.batch_size < min_batch_size:
                raise ValueError(
                    f'For multi-GPU fusion training, --batch_size must be at least {min_batch_size} '
                    f'so that each GPU receives at least 2 samples. Got {opts.batch_size} for GPUs {gpu_ids}.')
            AE_Encoder = torch.nn.DataParallel(AE_Encoder, device_ids=gpu_ids, output_device=gpu_ids[0])
            AE_Decoder = torch.nn.DataParallel(AE_Decoder, device_ids=gpu_ids, output_device=gpu_ids[0])
            fusion_net = torch.nn.DataParallel(fusion_net, device_ids=gpu_ids, output_device=gpu_ids[0])
    optimizer1 = optim.Adam(AE_Encoder.parameters(), lr=lr)
    optimizer2 = optim.Adam(AE_Decoder.parameters(), lr=lr)
    optimizer_fu = optim.Adam(fusion_net.parameters(), lr=lr)
    scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer1, [epochs_gap // 3, epochs_gap // 3 * 2], gamma=0.2)
    scheduler2 = torch.optim.lr_scheduler.MultiStepLR(optimizer2, [epochs_gap // 3, epochs_gap // 3 * 2], gamma=0.2)
    scheduler_fu = torch.optim.lr_scheduler.MultiStepLR(optimizer_fu, [100 // 3+epochs_gap, 100 // 3 * 2+epochs_gap], gamma=0.9)

    # 2.data
    dataset = Fusion_Data(opts)
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=opts.batch_size, shuffle=True, num_workers=opts.nThreads, drop_last=True)
    # 3.loss
    MSELoss = nn.MSELoss()
    SmoothL1Loss = nn.SmoothL1Loss()
    L1Loss = nn.L1Loss()
    ssim = kornia.losses.SSIMLoss(11, reduction='mean')
    criteria_fusion = Fusionloss().to(device)

    # 4. Training
    save_dir = './result/train/' + opts.dataset
    checkpoint_dir = os.path.join(opts.checkpoint_root, opts.dataset)
    print(save_dir)
    for save_name in ['fu', 'weight','decom','recon']:
        os.makedirs(os.path.join(save_dir, save_name), exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print('============ Training Begins ===============')
    for iteration in range(epochs):
        phase_i = iteration < epochs_gap
        should_save_preview = opts.fu_vis_freq > 0 and (iteration + 1) % opts.fu_vis_freq == 0
        preview_saved = False

        if phase_i:
            AE_Encoder.train()
            AE_Decoder.train()
            fusion_net.eval()
        else:
            AE_Encoder.eval()
            AE_Decoder.eval()
            fusion_net.train()

        for step, (ir, vi, vi_Cb, vi_Cr, img_name) in enumerate(train_loader):
            if len(ir.shape) > 4:
                ir, vi, vi_Cb, vi_Cr = ir.squeeze(1), vi.squeeze(1), vi_Cb.squeeze(1), vi_Cr.squeeze(1)
            if is_cuda:
                ir = ir.to(device)
                vi = vi.to(device)
                vi_Cb = vi_Cb.to(device)
                vi_Cr = vi_Cr.to(device)

            optimizer1.zero_grad()
            optimizer2.zero_grad()

            if phase_i: #Phase I
                feature_I_1, feature_I_2, feature_I_B, feature_I_D, feature_V_1, feature_V_2, feature_V_B, feature_V_D = AE_Encoder(
                    ir, vi)
                img_recon_vi = AE_Decoder(feature_V_B, feature_V_D, feature_V_2)
                img_recon_ir = AE_Decoder(feature_I_B, feature_I_D, feature_I_2)

                cc_loss_B = cc(feature_V_B, feature_I_B)
                cc_loss_D = cc(feature_V_D, feature_I_D)
                mse_loss_B = L1Loss(feature_I_B, feature_V_B)
                loss_decomp = 1 * (cc_loss_D - cc_loss_B + torch.tanh(mse_loss_B))

                mse_loss_VF = 5 * ssim(vi, img_recon_vi) + MSELoss(vi, img_recon_vi)
                mse_loss_IF = 5 * ssim(ir, img_recon_ir) + MSELoss(ir, img_recon_ir)
                Gradient_loss = L1Loss(kornia.filters.SpatialGradient()(vi),
                                       kornia.filters.SpatialGradient()(img_recon_vi))
                Gradient_loss_ir = L1Loss(kornia.filters.SpatialGradient()(ir),
                                          kornia.filters.SpatialGradient()(img_recon_ir))

                loss = 5 * mse_loss_VF + 5 * mse_loss_IF + 10 * Gradient_loss + 10 * Gradient_loss_ir  + 0.01 * loss_decomp
                loss.backward()
                clip_grad_norm_value = 0.01
                nn.utils.clip_grad_norm_(
                    AE_Encoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
                nn.utils.clip_grad_norm_(
                    AE_Decoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
                optimizer1.step()
                optimizer2.step()

                print('Epoch/step: %d/%d, loss: %.5f, lr: %5f' % (
                    iteration + 1, step + 1, loss.item(), optimizer1.state_dict()['param_groups'][0]['lr']))
                print(mse_loss_VF.item(), mse_loss_IF.item(), Gradient_loss.item(), loss_decomp.item())
                if should_save_preview and not preview_saved:
                    save_recon_preview(
                        save_dir, iteration + 1, img_name, ir, vi, vi_Cb, vi_Cr,
                        img_recon_ir, img_recon_vi, max_images=opts.fu_vis_num)
                    preview_saved = True
            
            else:  # Phase II
                optimizer_fu.zero_grad()

                feature_I_1, feature_I_2, feature_I_B, feature_I_D, feature_V_1, feature_V_2, feature_V_B, feature_V_D = AE_Encoder(ir, vi)
                ir_vi_B, ir_vi_D, ir_vi_cross = fusion_net(feature_I_B, feature_V_B, feature_I_D, feature_V_D,feature_I_2, feature_V_2)
                img_fusion = AE_Decoder(ir_vi_B, ir_vi_D, ir_vi_cross)

                loss_fusion, loss_in, loss_grad, loss_ssim = criteria_fusion(vi, ir, img_fusion)
                loss = loss_fusion

                print('Epoch/step: %d/%d, loss: %.5f, lr: %5f' % (
                    iteration + 1, step + 1, loss.item(), optimizer_fu.state_dict()['param_groups'][0]['lr']))
                print(loss_ssim.item(), loss_in.item(), loss_grad.item())

                loss.backward()
                optimizer_fu.step()

                if should_save_preview and not preview_saved:
                    save_fusion_preview(
                        save_dir, iteration + 1, img_name, ir, vi, vi_Cb, vi_Cr,
                        img_fusion, max_images=opts.fu_vis_num)
                    preview_saved = True

        if (iteration + 1) % 10 == 0:
            save_fusion_weights(
                save_dir, checkpoint_dir, AE_Encoder, AE_Decoder, fusion_net, iteration + 1,
                include_fusion=not phase_i)

        if phase_i:  # Phase I
            scheduler1.step()
            scheduler2.step()
        else: # Phase II
            scheduler_fu.step()

    save_fusion_weights(save_dir, checkpoint_dir, AE_Encoder, AE_Decoder, fusion_net, None)
