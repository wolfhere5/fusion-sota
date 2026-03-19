
import time
import numpy as np
from tqdm import tqdm, trange
import scipy.io as scio
import torch
from torch.optim import Adam
from torch.autograd import Variable
import utils
from focal_frequency_loss import FocalFrequencyLoss

from basic_3_3 import PVTNet
from args_fusion import args
import pytorch_msssim
import loss
import RGB_YCrCb
import os
import torch.nn.functional as F
from torchvision.utils import save_image
def mask(infrared_img, visible_y_img, fused_img, patch_size):
	# 计算红外图像和融合图像之间的像素差
	diff_infrared_fused = torch.abs(infrared_img - fused_img)

	# 计算可见光Y通道和融合图像之间的像素差
	diff_visible_fused = torch.abs(visible_y_img - fused_img)

	# 累加两个差异
	# total_diff = diff_infrared_fused + diff_visible_fused

	# 初始化掩模
	batch_size = infrared_img.shape[0]
	masks_ir = torch.zeros_like(infrared_img)
	masks_vis = torch.zeros_like(visible_y_img)
	for b in range(batch_size):
		# 对每个批次的图像计算中位数
		median = get_median(diff_infrared_fused, patch_size)
		median_batch = median.expand_as(infrared_img[b])

		# 创建掩模，大于中位数的为0，否则为1
		mask_ir = torch.where(diff_infrared_fused[b] > median_batch, torch.zeros_like(infrared_img[b]),
						   torch.ones_like(infrared_img[b]))
		masks_ir[b] = mask_ir

		# 对每个批次的图像计算中位数
		median = get_median(diff_visible_fused, patch_size)
		median_batch = median.expand_as(infrared_img[b])

		# 创建掩模，大于中位数的为0，否则为1
		mask_vis = torch.where(diff_visible_fused[b] > median_batch, torch.zeros_like(visible_y_img[b]),
						   torch.ones_like(visible_y_img[b]))
		masks_vis[b] = mask_vis

	return masks_ir,masks_vis


def get_median(diff, patch_size):
	k = diff.numel()*3//5
	return diff.view(-1).kthvalue(k)[0]
def main():
	# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
	original_ir_imgs_path = utils.list_images(args.ir_datasets)
	original_vi_imgs_path = utils.list_images(args.vi_datasets)
	train_num = 1024
	original_ir_imgs_path = original_ir_imgs_path[:train_num]
	original_vi_imgs_path = original_vi_imgs_path[:train_num]
	# random.shuffle(original_ir_imgs_path)
	# random.shuffle(original_vi_imgs_path)
	# for i in range(5):w
	i = 3
	train(i, original_ir_imgs_path, original_vi_imgs_path)


def train(i, original_ir_imgs_path, original_vi_imgs_path):
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

	batch_size = args.batch_size

	# load network model, RGB
	in_c = 3 # 1 - gray; 3 - RGBMM
	if in_c == 1:
		img_model = 'L'
	else:
		img_model = 'RGB'
	input_nc = 2
	# output_nc = 1
	PVTNet_model = PVTNet()
	# PVTNet_model.to(device)
	# PVTNet_model = torch.nn.DataParallel(PVTNet_model)

	# os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # 代表使用的第一块，第三块，第四块和第五块卡
	# device_ids = [0, 1]
	# PVTNet_model = nn.DataParallel(PVTNet_model, device_ids=device_ids)
	# PVTNet_model = PVTNet_model.cuda()

	# if torch.cuda.device_count() > 1:
	# 	print("Let's use", torch.cuda.device_count(), "GPUs!")
	# 	model = nn.DataParallel(PVTNet_model)
	#
	# # 然后将模型移动到GPU上
	# model.to("cuda:1")

	if args.resume is not None:
		print('Resuming, initializing using weight from {}.'.format(args.resume))
		# PVTNet_model.load_state_dict(torch.load(args.resume))
		PVTNet_model.load_state_dict(torch.load(args.resume, map_location=device))
	# input_tensor = input_tensor.to(device)

	# 接下来是你的模型调用

	# PVTNet_model.cuda()
	PVTNet_model.to(device)
	# print(PVTNet_model)
	# 加载预训练的分类模型
	# one-hot标签[白天概率，夜晚概率]
	# cls_model = Illumination_classifier(input_channels=3)
	# cls_model.load_state_dict(torch.load('pretrained/best_cls.pth'))
	# cls_model.to(device)
	# # cls_model = cls_model.cuda()
	# cls_model.eval()


	optimizer = Adam(PVTNet_model.parameters(), args.lr)
	# mse_loss = torch.nn.MSELoss()
	ssim_loss = pytorch_msssim.msssim

	tbar = trange(args.epochs)
	print('Start training.....')

	# creating save path
	temp_path_model = os.path.join(args.save_model_dir, args.ssim_path[i])
	if os.path.exists(temp_path_model) is False:
		os.mkdir(temp_path_model)

	temp_path_loss = os.path.join(args.save_loss_dir, args.ssim_path[i])
	if os.path.exists(temp_path_loss) is False:
		os.mkdir(temp_path_loss)


	# Loss_pixel_1 = []
	Loss_fre = []
	Loss_pixel_2 = []
	# Loss_ssim = []
	Loss_grad = []
	Loss_all = []
	Loss_delta = []
	# Loss_en = []



	# enhanced_outputs = []
	# enhanced_outputs = []


	# all_ssim_loss = 0.
	# all_pixel_loss_1 = 0.
	all_fre_loss = 0.
	all_pixel_loss_2 = 0.
	all_grad_loss = 0.
	all_delta_loss = 0.
	# all_en_loss= 0.
	# all_per_loss = 0..
	for e in tbar:
		# print('Epoch %d.....' % e)
		# load training database
		if e < args.epochs // 2:
			lr = args.lr
		else:
			lr = args.lr * (args.epochs - e) / (args.epochs - args.epochs // 2)
			# lr = 0.0008
		# 修改学习率
		for param_group in optimizer.param_groups:
			param_group['lr'] = lr
		image_set_ir, batches = utils.load_dataset(original_ir_imgs_path, batch_size)
		image_set_vi, batches = utils.load_dataset(original_vi_imgs_path, batch_size)
		PVTNet_model.train()
		count = 0
		for batch in range(batches):
			image_paths_ir = image_set_ir[batch * batch_size:(batch * batch_size + batch_size)]
			image_paths_vi = image_set_vi[batch * batch_size:(batch * batch_size + batch_size)]
			img_ir = utils.get_train_images_auto(image_paths_ir, height=args.HEIGHT, width=args.WIDTH, mode='L')
			img_vi = utils.get_train_images_auto(image_paths_vi, height=args.HEIGHT, width=args.WIDTH, mode='RGB')
			# save_image(img_ir, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'ir_0.png'))
			# save_image(img_vi, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'vis_0.png'))
			img_ir=img_ir/255
			# print(f'img_ir min: {img_ir.min()}, max: {img_ir.max()}')

			img_vi=img_vi/255
			# print(f'img_vi min: {img_vi.min()}, max: {img_vi.max()}')
			# save_image(img_ir, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'ir_00.png'))
			# save_image(img_vi, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'vis_00.png'))
			# img_ir = img_ir.cuda()
			# img_vi = img_vi.cuda()
			count += 1
			optimizer.zero_grad()
			img_ir = Variable(img_ir, requires_grad=False)
			img_vi = Variable(img_vi, requires_grad=False)
			img_ir = img_ir.to(device)  # 将张量移动到指定的设备
			img_vi = img_vi.to(device)  # 同上zuo
			img_vi_ycrcb = RGB_YCrCb.RGB2YCrCb(img_vi)
			img_vi_ycrcb = img_vi_ycrcb[:, :1, :, :]

			img_ir = img_ir.to(device)
			img_vi_ycrcb = img_vi_ycrcb.to(device)
			# print(img_ir.shape)
			# print(img_vi_ycrcb.shape)
			# E = torch.cat((img_ir, img_vi_ycrcb), dim=1)

			# save_image(img_ir, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'ir_000.png'))
			# save_image(img_vi_ycrcb, os.path.join('D:/xhl_ws/rethink/final/cailiao', 'vis_000.png'))

			e1,e2,e3,e4 = PVTNet_model.encoder(img_ir, img_vi_ycrcb)

			# e1,e2,e3,e4= PVTNet_model.hybird(e1,e2,e3,e4)

			outputs = PVTNet_model.decoder_conv(e1,e2,e3,e4)

			# print(outputs.shape)

			# en_outputs = PVTNet_model.enhance(outputs)

			# e1,e2,e3,e4 = PVTNet_model.encoder(E)
			# e4 = PVTNet_model.trans(e4)
			# outputs = PVTNet_model.Decoder(e1,e2,e3,e4)

			# e1_1,e3_1,e4_1 = PVTNet_model.encoder(E)
			# e1_1,e3_1,e4_1 = PVTNet_model.hybrid(e1_1,e3_1,e4_1)
			# outputs = PVTNet_model.decoder(e1_1,e3_1,e4_1)
			# resolution loss
			x_ir = Variable(img_ir.data.clone(), requires_grad=False)#Variable是PyTorch中的一个类，它封装了张量（Tensor）并具有自动求导（Autograd）的功能。
			img_vi_ycrcb = Variable(img_vi_ycrcb.data.clone(), requires_grad=False)
			# img_vi_ycrcb = img_vi_ycrcb[:,:1]
			x_ir = x_ir.to(device)  # 将张量移动到指定的设备
			img_vi_ycrcb = img_vi_ycrcb.to(device)  # 同上
			# ssim_loss_value = 0.
			# pixel_loss_value_1 = 0.
			pixel_loss_value_2 = 0.
			fre_loss_value = 0.
			delta_loss_value = 0.
			# en_loss_value = 0.
			# per_loss_value = 0.
			grad_loss_value = 0.
			focal_loss = FocalFrequencyLoss()
			# en_loss = MSEPSNRLoss()
			for output in outputs:
				# print(f'output min: {output.min()}, max: {output.max()}')

				# # 使用预训练的分类模型，得到可见光图片属于白天还是夜晚的概率
				# pred = cls_model(img_vi)
				# day_p = pred[:, 0]
				# night_p = pred[:, 1]
				# vis_weight = day_p / (day_p + night_p+0.00001)#比较小的数
				# inf_weight = 1 - vis_weight
				# # print(f"inf_weight shape: {inf_weight.shape}")
				# # print(f"outputs shape: {outputs.shape}")
				# # pixel l1_loss
				# pixel_loss_temp_1 = F.l1_loss(inf_weight[:, None, None, None] * output,
				# 					   inf_weight[:, None, None, None] *x_ir) + F.l1_loss(
				# 	vis_weight[:, None, None, None] * output,
				# 	vis_weight[:, None, None, None] * img_vi_ycrcb)
				# # print(f"outputs shape: {Loss_pia.shape}")
				# print(f'img_output_ycrcb min: {output.min()}, max: {output.max()}')
				# print(f'img_ir_ycrcb min: {x_ir.min()}, max: {x_ir.max()}')
				# print(f'img_vi_ycrcb min: {img_vi_ycrcb.min()}, max: {img_vi_ycrcb.max()}')

				fre_ir_loss_temp = focal_loss(output, x_ir)  # 注意调用.forward()或直接使用类实例作为函数
				fre_vi_loss_temp = focal_loss(output, img_vi_ycrcb)


				# enhanced_output = PVTNet_model.enhance(output)
				# enhanced_outputs.append(enhanced_output)
				# en_ir_loss_temp = en_loss(output, x_ir)
				# en_vis_loss_temp = en_loss(output, img_vi_ycrcb)
				# print(fre_ir_loss_temp)
				# print(fre_vi_loss_temp)

				pixel_loss_temp_2 = loss.L_Int(x_ir, img_vi_ycrcb, output)

				# ssim_ir_loss_temp = ssim_loss(output, x_ir, normalize=True)
				# ssim_vi_loss_temp = ssim_loss(output, img_vi_ycrcb, normalize=True)

				# per_loss_value_temp1,s1 = loss_per1.per_loss(x_ir, output)
				# per_loss_value_temp2,s2 = loss_per1.per_loss(img_vi_ycrcb, output)
				# w1 = s1 / (s1 + s2)
				# w2 = s2 / (s1 + s2)
				grad_loss_value_temp1 = loss.L_Grad(x_ir, img_vi_ycrcb, output)


				# ssim_loss_value += 0.5*(1-ssim_ir_loss_temp)+0.5*(1-ssim_vi_loss_temp)
				# ssim_loss_value += w1 * (1 - ssim_ir_loss_temp) + w2 * (1 - ssim_vi_loss_temp)
				# pixel_loss_value_1 += pixel_loss_temp_1
				pixel_loss_value_2 += pixel_loss_temp_2

				fre_loss_value += 0.5 * fre_ir_loss_temp + 0.5 * fre_vi_loss_temp

				mask_ir,mask_vis = mask(img_ir, img_vi_ycrcb, output, patch_size=256)
				delta_loss_value += 0.5 * F.l1_loss(output * mask_ir, x_ir * mask_ir) + 0.5 * F.l1_loss(output * mask_vis, img_vi_ycrcb * mask_vis)

				# per_loss_value += 0.5*per_loss_value_temp1 + 0.5*per_loss_value_temp2
				# per_loss_value += w1 * per_loss_value_temp1 + w2 * per_loss_value_temp2
				grad_loss_value += grad_loss_value_temp1
				# en_loss_value += en_ir_loss_temp + en_vis_loss_temp
			# ssim_loss_value /= len(outputs)
			# pixel_loss_value_1 /= len(outputs)
			pixel_loss_value_2 /= len(outputs)
			fre_loss_value /= len(outputs)
			# per_loss_value /= len(outputs)
			grad_loss_value /= len(outputs)
			delta_loss_value /= len(outputs)
			# en_loss_value /= len(outputs)
			# total loss
			# total_loss = pixel_loss_value + grad_loss_value
			# total_loss = ssim_loss_value * 100 + 0.5 * pixel_loss_value + grad_loss_value
			# total_loss =0.5 * pixel_loss_value + ssim_loss_value * 100 + grad_loss_value + 0.001 * per_loss_value
			# total_loss =args.w_pixel_1 * pixel_loss_value_1 + args.w_ssim * ssim_loss_value  + args.w_grad*grad_loss_value + args.w_pixel_2 * pixel_loss_value_2
			total_loss = grad_loss_value * args.w_grad + fre_loss_value * args.w_fre + args.w_pixel_2 * pixel_loss_value_2 + args.w_delta * delta_loss_value
            # total_loss = args.w_pixel_1 * pixel_loss_value_1 + args.w_pixel_2 * pixel_loss_value_2 + args.w_grad * grad_loss_value
			total_loss.backward()
			optimizer.step()

			# all_ssim_loss += ssim_loss_value.item()
			all_fre_loss += fre_loss_value.item()
			# all_en_loss += en_loss_value.item()
			# all_per_loss += per_loss_value.item()
			# all_pixel_loss_1 += pixel_loss_value_1.item()
			all_pixel_loss_2 += pixel_loss_value_2.item()
			all_grad_loss += grad_loss_value.item()
			all_delta_loss += delta_loss_value.item()
			# if (batch + 1) % args.log_interval == 0:
			# 	mesg = "{}\tEpoch {}:\t[{}/{}]\t pixel_1 loss: {:.6f}\t pixel_2 loss: {:.6f},m,\t ssim loss: {:.6f}\t grad loss: {:.6f}\t total: {:.6f}".format(
			# 		time.ctime(), e + 1, count, batches,
			# 					  all_pixel_loss_1 / args.log_interval,
			# 					  all_pixel_loss_2 / args.log_interval,
			# 					  all_ssim_loss / args.log_interval,
			# 		              all_grad_loss / args.log_interval,
			# 					  # (all_pixel_loss*0.5 + all_grad_loss + all_ssim_loss * 100) / args.log_interval
			# 					  (all_pixel_loss_1 * args.w_pixel_1 + all_grad_loss*args.w_grad + all_ssim_loss * args.w_ssim+all_pixel_loss_2 * args.w_pixel_2) / args.log_interval
			# 	)
			if (batch + 1) % args.log_interval == 0:
				mesg = "{}\tEpoch {}:\t[{}/{}]\t grad loss: {:.6f}\t pixel loss: {:.6f}\t fre loss: {:.6f}\t delta loss: {:.6f}\t total: {:.6f}".format(
					time.ctime(), e + 1, count, batches,
									  all_grad_loss / args.log_interval,
                                      # all_ssim_loss / args.log_interval,
									  # all_pixel_loss_1 / args.log_interval,
									  all_pixel_loss_2 / args.log_interval,
									  all_fre_loss / args.log_interval,
									  all_delta_loss / args.log_interval,
									  # all_en_loss / args.log_interval,
						# (all_pixel_loss*0.5 + all_grad_loss + all_ssim_loss * 100) / args.log_interval
									(
									all_grad_loss * args.w_grad + all_fre_loss * args.w_fre + all_pixel_loss_2 * args.w_pixel_2 + all_delta_loss * args.w_delta) / args.log_interval
				# all_pixel_loss_1 * args.w_pixel_1 + all_grad_loss * args.w_grad + all_ssim_loss * args.w_ssim + all_pixel_loss_2 * args.w_pixel_2) / args.log_interval
				)
				print(mesg)
				# tbar.set_description(mesg)
				# Loss_pixel_1.append(all_pixel_loss_1 / args.log_interval)
				Loss_pixel_2.append(all_pixel_loss_2 / args.log_interval)
				# Loss_ssim.append(all_ssim_loss / args.log_interval)
				Loss_delta.append(all_delta_loss / args.log_interval)
				Loss_grad.append(all_grad_loss / args.log_interval)
				Loss_fre.append(all_fre_loss / args.log_interval)
				# Loss_all.append((all_ssim_loss * 1000 + 50 * all_grad_loss + all_per_loss) / args.log_interval)
				# Loss_all.append((all_pixel_loss_1 * args.w_pixel_1 + all_grad_loss * args.w_grad + all_ssim_loss * args.w_ssim+all_pixel_loss_2 * args.w_pixel_2) / args.log_interval)
				Loss_all.append((all_grad_loss * args.w_grad + all_fre_loss * args.w_fre + all_pixel_loss_2 * args.w_pixel_2 + all_delta_loss * args.w_delta) / args.log_interval)
				# all_ssim_loss = 0.
				# all_pixel_loss_1 = 0.
				all_pixel_loss_2 = 0.
				all_fre_loss = 0.
				# all_per_loss = 0.
				all_delta_loss = 0.
				all_grad_loss = 0.

			# if (batch + 1) % (200 * args.log_interval) == 0:
			if (batch + 1) % (784 * args.log_interval) == 0:
				#                                batch_size=4
				# save model
				PVTNet_model.eval()
				# densefuse_model.cpu()
				PVTNet_model.to(device)
				# PVTNet.cuda()
				save_model_filename = args.ssim_path[i] + '/' + "Epoch_" + str(e) + "_iters_" + str(count) + "_" + \
									  str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + args.ssim_path[
										  i] + ".model"
				save_model_path = os.path.join(args.save_model_dir, save_model_filename)
				torch.save(PVTNet.state_dict(), save_model_path)
				# save loss data
				# # pixel_ill loss
				# loss_data_pixel_1 = np.array(Loss_pixel_1)
				# loss_filename_path = args.ssim_path[i] + '/' + "loss_pixel_ill_epoch_" + str(
				# 	args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
				# 					 args.ssim_path[i] + ".mat"
				# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				# scio.savemat(save_loss_path, {'loss_pixel_ill': loss_data_pixel_1})

				# pixel loss
				loss_data_pixel_2 = np.array(Loss_pixel_2)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_pixel_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_pixel': loss_data_pixel_2})

				# fre loss
				loss_data_fre = np.array(Loss_fre)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_fre_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_fre': loss_data_fre})

				# grad loss
				loss_data_grad = np.array(Loss_grad)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_grad_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_grad': loss_data_grad})

				# # SSIM loss
				# loss_data_ssim = np.array(Loss_ssim)
				# loss_filename_path = args.ssim_path[i] + '/' + "loss_ssim_epoch_" + str(
				# 	args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
				# 					 args.ssim_path[i] + ".mat"
				# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				# scio.savemat(save_loss_path, {'loss_ssim': loss_data_ssim})

				# per loss
				# loss_data_per = np.array(Loss_per)
				# loss_filename_path = args.ssim_path[i] + '/' + "loss_per_epoch_" + str(
				# 	args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
				# 					 args.ssim_path[i] + ".mat"
				# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				# scio.savemat(save_loss_path, {'loss_per': loss_data_per})

				# delta loss
				loss_data_delta = np.array(Loss_delta)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_delta_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_delta': loss_data_delta})
				# all loss
				loss_data_total = np.array(Loss_all)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_total_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_total': loss_data_total})

				PVTNet_model.train()
				# PVTNet_model.cuda()
				PVTNet_model.to(device)
				tbar.set_description("\nCheckpoint, trained model saved at", save_model_path)

	# # pixel loss
	# # loss_data_pixel = np.array(Loss_pixel)
	# loss_data_pixel_1 = np.array(Loss_pixel_1)
	# loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_pixel_ill_epoch_" + str(
	# 	args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
	# 					 args.ssim_path[i] + ".mat"
	# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	# scio.savemat(save_loss_path, {'loss_pixel_ill': loss_data_pixel_1})

	loss_data_pixel_2 = np.array(Loss_pixel_2)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_pixel_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_pixel': loss_data_pixel_2})

	loss_data_fre = np.array(Loss_fre)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_fre_pixel_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_fre': loss_data_fre})

	# loss_data_en= np.array(Loss_en)
	# loss_filename_path = args.ssim_path[i] + '/' + "Final_en_pixel_epoch_" + str(
	# 	args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
	# 					 args.ssim_path[i] + ".mat"
	# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	# scio.savemat(save_loss_path, {'loss_fre': loss_data_en})


	# grad loss
	loss_data_grad = np.array(Loss_grad)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_grad_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_ssim': loss_data_grad})
	# delta loss
	loss_data_delta = np.array(Loss_delta)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_delta_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_delta': loss_data_delta})
	# per loss
	# loss_data_per = np.array(Loss_per)
	# loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_per_epoch_" + str(
	# 	args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
	# 					 args.ssim_path[i] + ".mat"
	# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	# scio.savemat(save_loss_path, {'loss_per': loss_data_per})
	# # all loss
	loss_data_total = np.array(Loss_all)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_total_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_total': loss_data_total})
	# save model
	PVTNet_model.eval()
	# densefuse_model.cpu()
	# PVTNet_model.cuda()
	PVTNet_model.to(device)
	save_model_filename = args.ssim_path[i] + '/' "basic_303_10_5_90_15_" +"_delta_" + str(args.w_delta)+ "_grad_" + str(args.w_grad)+"_pixel_" + str(args.w_pixel_2)+"_fre_" + str(args.w_fre) + "_epochs_"+str(args.epochs)+".model"
	save_model_path = os.path.join(args.save_model_dir, save_model_filename)
	torch.save(PVTNet_model.state_dict(), save_model_path)

	print("\nDone, trained model saved at", save_model_path)


if __name__ == "__main__":
	main()
