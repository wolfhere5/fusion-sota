import torch
import os
from model import C2RF
from dataset import TestData, Generate_Reg_Data, imsave
from tqdm import tqdm
from options import TrainOptions
from scipy import io
from utils.utils import checkboard
import torchvision.transforms.functional as TF

if __name__ == '__main__':
    parser = TrainOptions()
    opts = parser.parse()

    # =================================================================================================
    # Generate new test data
    # =================================================================================================
    # print('============ Generating Begins ===============')
    # gene_dataset = Generate_Reg_Data(opts)
    # gene_dataloader = torch.utils.data.DataLoader(
    #     gene_dataset, batch_size=1, shuffle=False, num_workers=opts.nThreads)
    # p_bar = tqdm(enumerate(gene_dataloader), total=len(gene_dataloader))
    # for idx, (image_ir, image_vi, image_ir_warp, image_vi_warp, deformation) in p_bar:
    #     pass

    # 1.modal
    if not torch.cuda.is_available():
        raise RuntimeError('C2RF test requires CUDA.')
    device = torch.device('cuda:%d' % opts.gpu)
    torch.cuda.set_device(opts.gpu)

    model = C2RF().to(device)
    model_path = os.path.join(opts.checkpoint_root, opts.dataset)
    model.AE_encoder.load_state_dict(torch.load(os.path.join(model_path, 'Encoder.pth'), map_location=device))
    model.AE_decoder.load_state_dict(torch.load(os.path.join(model_path, 'Decoder.pth'), map_location=device))
    model.fusion_layer.load_state_dict(torch.load(os.path.join(model_path, 'Fusion_layer.pth'), map_location=device))
    model.reg_net.load_state_dict(torch.load(os.path.join(model_path, 'RegNet.pth'), map_location=device))
    model.eval()

    # data
    test_dataset = TestData(opts)
    p_bar = tqdm(enumerate(test_dataset), total=len(test_dataset))
    reg_dir_name = 'reg_ir' if test_dataset.warp_modality == 'ir' else 'reg_vi'

    # test
    print('============ Testing Begins ===============')
    save_dir = './result/test/%s/' % (opts.dataset)
    for save_name in ['reg_cb', reg_dir_name, 'reg_fu', 'reg_flow']:
        os.makedirs(os.path.join(save_dir, save_name), exist_ok=True)
    for idx, [ir, vi, moving_warp, name] in p_bar:
        vi = vi.to(device)
        ir = ir.to(device)
        moving_warp = moving_warp.to(device)
        with torch.no_grad():
            moving_reg, fusion_reg, disp, flow = model.forward(
                moving_warp, ir, vi, moving_modal=test_dataset.warp_modality)

            # save checkboard
            if test_dataset.warp_modality == 'ir':
                checkboard_image = checkboard(moving_reg, vi)
            else:
                checkboard_image = checkboard(ir, moving_reg)
            checkboard_save_name = os.path.join(save_dir, 'reg_cb',name)
            TF.to_pil_image(checkboard_image.squeeze(0)).save(checkboard_save_name)

            # save registered moving image
            reg_save_name = os.path.join(save_dir, reg_dir_name, name)
            imsave(moving_reg, reg_save_name)

            # save reg_fu
            reg_fu_save_name = os.path.join(save_dir, 'reg_fu',name)
            imsave(fusion_reg, reg_fu_save_name)
            
            # save reg_flow
            reg_flow_save_name = os.path.join(save_dir, 'reg_flow',name)
            io.savemat(reg_flow_save_name.replace('png', 'mat'), {'flow': flow.cpu().numpy()})
    
    

