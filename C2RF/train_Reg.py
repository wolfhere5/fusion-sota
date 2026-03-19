import os
import glob
import re
import torch
from dataset import *
from options import TrainOptions
from model import C2RF
from utils.saver import Saver


def parse_gpu_ids(opts):
    if opts.gpu_ids:
        gpu_ids = [int(i.strip()) for i in opts.gpu_ids.split(',') if i.strip()]
    else:
        gpu_ids = [opts.gpu]
    return gpu_ids


def extract_epoch_from_path(path):
    match = re.search(r'ep(\d+)', os.path.basename(path))
    if match:
        return int(match.group(1))
    return None


def resolve_resume_path(resume_path):
    if os.path.isfile(resume_path):
        return resume_path
    if not os.path.isdir(resume_path):
        raise FileNotFoundError(f'Resume path does not exist: {resume_path}')

    direct_candidates = [
        os.path.join(resume_path, 'RegNet_resume.pth'),
        os.path.join(resume_path, 'RegNet_train_state.pth'),
    ]
    for candidate in direct_candidates:
        if os.path.isfile(candidate):
            return candidate

    search_dirs = [resume_path]
    weight_dir = os.path.join(resume_path, 'weight')
    if os.path.isdir(weight_dir):
        search_dirs.append(weight_dir)

    matches = []
    for search_dir in search_dirs:
        matches.extend(glob.glob(os.path.join(search_dir, 'RegNet_train_state_ep*.pth')))

    if not matches:
        plain_weight_candidates = [os.path.join(resume_path, 'RegNet.pth')]
        for search_dir in search_dirs:
            plain_weight_candidates.extend(glob.glob(os.path.join(search_dir, 'RegNet_ep*.pth')))
        plain_weight_candidates = [path for path in plain_weight_candidates if os.path.isfile(path)]
        if plain_weight_candidates:
            plain_weight_candidates = sorted(
                set(plain_weight_candidates),
                key=lambda path: (
                    extract_epoch_from_path(path) if extract_epoch_from_path(path) is not None else -1,
                    os.path.getmtime(path)),
                reverse=True)
            return plain_weight_candidates[0]
        raise FileNotFoundError(
            f'Could not resolve a registration resume checkpoint from: {resume_path}')

    matches = sorted(
        set(matches),
        key=lambda path: (
            extract_epoch_from_path(path) if extract_epoch_from_path(path) is not None else -1,
            os.path.getmtime(path)),
        reverse=True)
    return matches[0]


def prepare_resume(model, opts, train_loader):
    if not opts.resume:
        model.set_scheduler(opts, last_ep=-1)
        return 0, 0, None

    resume_path = resolve_resume_path(opts.resume)
    inferred_epoch = extract_epoch_from_path(resume_path) or 0
    model.set_scheduler(opts, last_ep=max(inferred_epoch - 1, -1))
    resume_meta = model.load_resume(resume_path)

    start_epoch = resume_meta['epoch'] if resume_meta['has_training_state'] else inferred_epoch
    if start_epoch < 0:
        raise ValueError(f'Invalid resume epoch {start_epoch} from {resume_path}')
    if start_epoch >= opts.n_ep:
        raise ValueError(
            f'Resume checkpoint {resume_path} is already at epoch {start_epoch}, '
            f'but --n_ep is {opts.n_ep}. Increase --n_ep to continue training.')

    if not resume_meta['scheduler_loaded']:
        model.set_scheduler(opts, last_ep=max(start_epoch - 1, -1))

    if resume_meta['total_it'] is not None:
        total_it = resume_meta['total_it']
    else:
        total_it = start_epoch * len(train_loader)

    print(f'Resumed registration training from {resume_path}')
    print(f'  start_epoch={start_epoch}, total_it={total_it}')
    if not resume_meta['has_training_state']:
        print('  weights-only checkpoint detected; optimizer state was reinitialized.')
    if resume_meta['has_training_state'] and not resume_meta['optimizer_loaded']:
        print('  optimizer state was missing in the checkpoint and has been reinitialized.')
    if resume_meta['has_training_state'] and not resume_meta['scheduler_loaded']:
        print('  scheduler state was missing in the checkpoint and has been rebuilt from the epoch number.')

    return start_epoch, total_it, resume_path


def main_RF(opts):
    if not torch.cuda.is_available():
        raise RuntimeError('C2RF registration training requires CUDA.')
    gpu_ids = parse_gpu_ids(opts)
    torch.cuda.set_device(gpu_ids[0])
    if len(gpu_ids) > 1 and opts.batch_size < len(gpu_ids):
        raise ValueError(
            f'For multi-GPU registration training, --batch_size must be at least {len(gpu_ids)} '
            f'so that each GPU receives at least 1 sample. Got {opts.batch_size} for GPUs {gpu_ids}.')

    # --- Model Initialization ---
    model = C2RF(opts)
    model.setgpu(gpu_ids)
    model_path = os.path.join(opts.checkpoint_root, opts.dataset)
    os.makedirs(model_path, exist_ok=True)
    required_weights = ['Encoder.pth', 'Decoder.pth', 'Fusion_layer.pth']
    missing_weights = [name for name in required_weights if not os.path.isfile(os.path.join(model_path, name))]
    if missing_weights:
        raise FileNotFoundError(
            f'Missing fusion weights in {model_path}: {missing_weights}. Run train_Fu.py first.')
    model.fusion_fixed(model_path)
    print('\n--- Model loaded successfully ---')

    # --- Data Loading ---
    dataset = Registration_Data(opts)
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=opts.batch_size,
        shuffle=True,
        num_workers=opts.nThreads,
        drop_last=len(gpu_ids) > 1)
    print('\n--- Data loaded successfully ---')
    
    # --- Training Initialization ---
    ep0, total_it, _ = prepare_resume(model, opts, train_loader)
    print('start the training at epoch %d' % (ep0))

    # --- Display and Output Saver ---
    saver = Saver(opts)
    latest_model_path = os.path.join(model_path, 'RegNet.pth')
    latest_resume_path = os.path.join(model_path, 'RegNet_resume.pth')

    # --- Training ---
    for ep in range(ep0, opts.n_ep):
        dataset.set_epoch(ep)
        model.setg_epoch(ep)

        if ep <= 1500:
            for it, (image_vi, image_ir, image_vi_warp, image_ir_warp, deformation) in enumerate(train_loader):
                tensors = [image_ir, image_vi, image_ir_warp, image_vi_warp, deformation]
                tensors = [tensor.to(model.primary_device).detach() for tensor in tensors]
                tensors = [tensor.squeeze(1) if len(tensor.shape) > 4 else tensor for tensor in tensors]
                (image_ir, image_vi, image_ir_warp, image_vi_warp, deformation) = tensors
                # update model
                model.update_RF_warmup(image_ir, image_vi, image_ir_warp,image_vi_warp, deformation)

                if not opts.no_display_img:
                    saver.write_display(total_it, model)
                if (total_it + 1) % 10 == 0:
                    Reg_Img_loss = model.loss_reg_img
                    Reg_Field_loss = model.loss_reg_field
                    Total_loss = model.loss_total
                    print('total_it: %d (ep %d, it %d), lr %08f , Total Loss: %04f' % (
                        total_it, ep, it, model.reg_net_opt.param_groups[0]['lr'], Total_loss))
                    print('Reg_Img_loss: {:.4}, Reg_Field_loss: {:.4}'.format(Reg_Img_loss, Reg_Field_loss))
                total_it += 1

        else:
            for it, (image_vi,image_ir,image_vi_warp,image_ir_warp,
                    image_vi_warp_2,image_ir_warp_2,image_vi_warp_3,image_ir_warp_3,
                    deformation,deformation_2,deformation_3) in enumerate(train_loader):
                tensors = [image_ir, image_vi, image_ir_warp, image_vi_warp, deformation,
                        image_ir_warp_2, image_vi_warp_2, deformation_2,
                        image_ir_warp_3, image_vi_warp_3, deformation_3]
                tensors = [tensor.to(model.primary_device).detach() for tensor in tensors]
                tensors = [tensor.squeeze(1) if len(tensor.shape) > 4 else tensor for tensor in tensors]
                (image_ir, image_vi, image_ir_warp, image_vi_warp, deformation,
                image_ir_warp_2, image_vi_warp_2, deformation_2,
                image_ir_warp_3, image_vi_warp_3, deformation_3) = tensors

                # update model
                model.update_RF(image_ir, image_vi, image_ir_warp,image_vi_warp, deformation,
                                image_ir_warp_2,image_vi_warp_2, deformation_2,
                                image_ir_warp_3,image_vi_warp_3, deformation_3)
                
                if not opts.no_display_img:
                    saver.write_display(total_it, model)

                if (total_it + 1) % 10 == 0:
                    Reg_Img_loss = model.loss_reg_img
                    Reg_Field_loss = model.loss_reg_field
                    Contra_loss = model.loss_contra
                    Total_loss = model.loss_total
                    print('total_it: %d (ep %d, it %d), lr %08f , Total Loss: %04f' % (
                        total_it, ep, it, model.reg_net_opt.param_groups[0]['lr'], Total_loss))
                    print('Reg_Img_loss: {:.4}, Reg_Field_loss: {:.4}, Contra_loss: {:.4}'.format(
                        Reg_Img_loss, Reg_Field_loss, Contra_loss))
                total_it += 1

        if ((ep + 1) % opts.img_save_freq == 0) or ((ep + 1) == opts.n_ep):
            saver.display_img(ep + 1, it, model, opts, dataset.ir_list)
        if opts.n_ep_decay > -1:
            model.update_lr()
        model.save(latest_model_path, ep + 1, total_it)
        model.save_resume(latest_resume_path, ep + 1, total_it)
        if ((ep + 1) % opts.model_save_freq == 0) or ((ep + 1) == opts.n_ep):
            saver.write_model(ep + 1, opts.n_ep, model)
            model.save_resume(
                os.path.join(saver.model_dir, 'RegNet_train_state_ep%d.pth' % (ep + 1)),
                ep + 1,
                total_it)
    return


if __name__ == '__main__':
    parser = TrainOptions()
    opts = parser.parse()
    main_RF(opts)
