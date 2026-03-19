# test phase
import torch
from torch.autograd import Variable
from basic_3_3 import PVTNet
import utils
from args_fusion import args
import numpy as np
import time
# import cv2
import os
import RGB_YCrCb


def load_model(path, input_nc, output_nc):
    '''nest_model = Fuse_Unet(input_nc, output_nc)'''
    nest_model = PVTNet()
    nest_model.load_state_dict(torch.load(path))

    para = sum([np.prod(list(p.size())) for p in nest_model.parameters()])
    type_size = 4
    print('Model {} : params: {:4f}M'.format(nest_model._get_name(), para * type_size / 1000 / 1000))

    nest_model.eval()    #'''参数的评估'''
    nest_model.cuda()

    return nest_model


def _generate_fusion_image(model, img1, img2):
    e1,e2,e3,e4= model.encoder(img1, img2)
    img_fusion = model.decoder_conv(e1,e2,e3,e4)
    return img_fusion[0]


def run_demo(model, infrared_path, visible_path, output_path_root, index):
    ir_img = utils.get_test_images(infrared_path, height=None, width=None, mode='L')
    vis_img = utils.get_test_images(visible_path, height=None, width=None, mode='RGB')
    ir_img = ir_img / 255
    vis_img = vis_img / 255

    if args.cuda:
        ir_img = ir_img.cuda()
        vis_img = vis_img.cuda()
    ir_img = Variable(ir_img, requires_grad=False)
    vis_img = Variable(vis_img, requires_grad=False)

    image_vis = RGB_YCrCb.RGB2YCrCb(vis_img)
    image_vis_ycrcb = image_vis[:, :1, :, :]  # dimension = ir_img.size()
    img_fusion = _generate_fusion_image(model, ir_img, image_vis_ycrcb)
    fusion_ycrcb = torch.cat(
        (img_fusion, image_vis[:, 1:2, :, :],
         image_vis[:, 2:, :, :]),
        dim=1,
    )

    fusion_image = RGB_YCrCb.YCrCb2RGB(fusion_ycrcb)
    fusion_image = fusion_image * 255
    file_name = str(index) + '.png'
    output_path = output_path_root + file_name
    utils.tensor_save_rgbimage(fusion_image, output_path)
    print(output_path)

def main():
    test_path = r"D:\xhl_ws\12\lucky\dataset_test\2_MSRS/"
    output_path = r'D:\xhl_ws\rethink\AWFusion\rethink\test/'
    if os.path.exists(output_path) is False:
        os.mkdir(output_path)

    in_c = 3
    if in_c == 1:
        out_c = in_c
        mode = 'L'
        model_path = args.model_path_gray
    else:
        out_c = in_c
        mode = 'RGB'
    model_path = args.model_path_rgb      #调用的model地址

    with torch.no_grad():
        print('SSIM weight ----- ' + args.ssim_path[3])

        model = load_model(model_path, in_c, out_c)
        start = time.time()
        for i in range(1):
            index = i + 1
            # infrared_path = test_path + 'IR/' + str(index) + '.jpg'
            # visible_path = test_path + 'VI_RGB/' + str(index) + '.jpg'
            infrared_path = test_path + 'IR/'+ str(index) + '.png'
            visible_path = test_path + 'VI_RGB/'+ str(index) + '.png'
            # infrared_path = test_path + 'T1/'+ str(index) + '.png'
            # visible_path = test_path + 'FDG/'+ str(index) + '.png'
            # print(infrared_path)
            run_demo(model, infrared_path, visible_path, output_path, index)
        end = time.time()
        print('time:', end - start, 'S', '_average:', (end - start) / 1)
    print('Done......')


if __name__ == '__main__':
    main()
