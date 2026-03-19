def train(i, original_ir_imgs_path, original_vi_imgs_path):
	device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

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
	print(PVTNet_model)
	# 加载预训练的分类模型
	# one-hot标签[白天概率，夜晚概率]
	cls_model = Illumination_classifier(input_channels=3)
	cls_model.load_state_dict(torch.load('pretrained/best_cls.pth'))
	cls_model.to(device)
	# cls_model = cls_model.cuda()
	cls_model.eval()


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


	Loss_pixel = []
	Loss_ssim = []
	Loss_grad = []
	Loss_all = []
	all_ssim_loss = 0.
	all_pixel_loss = 0.
	all_grad_loss = 0.
	# all_per_loss = 0.
	for e in tbar:
		print('Epoch %d.....' % e)
		# load training database
		image_set_ir, batches = utils.load_dataset(original_ir_imgs_path, batch_size)
		image_set_vi, batches = utils.load_dataset(original_vi_imgs_path, batch_size)
		PVTNet_model.train()
		count = 0
		for batch in range(batches):
			image_paths_ir = image_set_ir[batch * batch_size:(batch * batch_size + batch_size)]
			image_paths_vi = image_set_vi[batch * batch_size:(batch * batch_size + batch_size)]
			img_ir = utils.get_train_images_auto(image_paths_ir, height=args.HEIGHT, width=args.WIDTH, mode='L')
			img_vi = utils.get_train_images_auto(image_paths_vi, height=args.HEIGHT, width=args.WIDTH, mode='RGB')
			# img_ir = img_ir.cuda()
			# img_vi = img_vi.cuda()
			count += 1
			optimizer.zero_grad()
			img_ir = Variable(img_ir, requires_grad=False)
			img_vi = Variable(img_vi, requires_grad=False)
			img_ir = img_ir.to(device)  # 将张量移动到指定的设备
			img_vi = img_vi.to(device)  # 同上
			img_vi_ycrcb = RGB_YCrCb.RGB2YCrCb(img_vi)
			img_vi_ycrcb = img_vi_ycrcb[:, :1, :, :]
			# vis_y_image, vis_cr_image, vis_cb_image = R2Y(img_vi)
			img_ir = img_ir.to(device)
			img_vi_ycrcb = img_vi_ycrcb.to(device)
			# img_ir = img_ir.cuda()
			# img_vi_ycrcb = img_vi_ycrcb.cuda()
			E = torch.cat((img_ir, img_vi_ycrcb), dim=1)

			# get fusion image
			# encoder
			# e = densefuse_model.encoder1(img_ir,img_vi)

			e1,e2,e3 = PVTNet_model(E)

			# e1_2,e2_2,e3_2,e4_2 = densefuse_model.encoder2(img_vi_ycrcb)
			# en = densefuse_model.fusion(en_ir,en_vi)
			# decoder
			outputs = PVTNet_model.decoder(e1,e2,e3,E)

			# resolution loss
			x_ir = Variable(img_ir.data.clone(), requires_grad=False)#Variable是PyTorch中的一个类，它封装了张量（Tensor）并具有自动求导（Autograd）的功能。
			img_vi_ycrcb = Variable(img_vi_ycrcb.data.clone(), requires_grad=False)
			# img_vi_ycrcb = img_vi_ycrcb[:,:1]
			x_ir = x_ir.to(device)  # 将张量移动到指定的设备
			img_vi_ycrcb = img_vi_ycrcb.to(device)  # 同上
			ssim_loss_value = 0.
			pixel_loss_value = 0.
			# per_loss_value = 0.
			grad_loss_value = 0.
			for output in outputs:

				# 使用预训练的分类模型，得到可见光图片属于白天还是夜晚的概率
				pred = cls_model(img_vi)
				day_p = pred[:, 0]
				night_p = pred[:, 1]
				vis_weight = day_p / (day_p + night_p+0.00001)#比较小的数
				inf_weight = 1 - vis_weight
				# print(f"inf_weight shape: {inf_weight.shape}")
				# print(f"outputs shape: {outputs.shape}")
				# pixel l1_loss
				pixel_loss_temp = F.l1_loss(inf_weight[:, None, None, None] * output,
									   inf_weight[:, None, None, None] *x_ir) + F.l1_loss(
					vis_weight[:, None, None, None] * output,
					vis_weight[:, None, None, None] * img_vi_ycrcb)
				# print(f"outputs shape: {Loss_pia.shape}")


				'''# pixel_loss_temp = loss.L_Int(x_ir, img_vi_ycrcb, output)'''
				ssim_ir_loss_temp = ssim_loss(output, x_ir, normalize=True)
				ssim_vi_loss_temp = ssim_loss(output, img_vi_ycrcb, normalize=True)
				# per_loss_value_temp1,s1 = loss_per1.per_loss(x_ir, output)
				# per_loss_value_temp2,s2 = loss_per1.per_loss(img_vi_ycrcb, output)
				# w1 = s1 / (s1 + s2)
				# w2 = s2 / (s1 + s2)
				grad_loss_value_temp1 = loss.L_Grad(x_ir, img_vi_ycrcb, output)


				ssim_loss_value += 0.5*(1-ssim_ir_loss_temp)+0.5*(1-ssim_vi_loss_temp)
				# ssim_loss_value += w1 * (1 - ssim_ir_loss_temp) + w2 * (1 - ssim_vi_loss_temp)
				'''# pixel_loss_value += pixel_loss_temp'''

				pixel_loss_value += pixel_loss_temp

				# per_loss_value += 0.5*per_loss_value_temp1 + 0.5*per_loss_value_temp2
				# per_loss_value += w1 * per_loss_value_temp1 + w2 * per_loss_value_temp2
				grad_loss_value += grad_loss_value_temp1

			ssim_loss_value /= len(outputs)
			pixel_loss_value /= len(outputs)
			# per_loss_value /= len(outputs)
			grad_loss_value /= len(outputs)
			# total loss
			# total_loss = pixel_loss_value + grad_loss_value
			# total_loss = ssim_loss_value * 100 + 0.5 * pixel_loss_value + grad_loss_value
			# total_loss =0.5 * pixel_loss_value + ssim_loss_value * 100 + grad_loss_value + 0.001 * per_loss_value
			total_loss =args.w_pixel * pixel_loss_value + args.w_ssim * ssim_loss_value  + args.w_grad*grad_loss_value
			total_loss.backward()
			optimizer.step()

			all_ssim_loss += ssim_loss_value.item()
			# all_per_loss += per_loss_value.item()
			# all_pixel_loss += pixel_loss_value.item()
			all_pixel_loss += pixel_loss_value.item()
			all_grad_loss += grad_loss_value.item()
			if (batch + 1) % args.log_interval == 0:
				mesg = "{}\tEpoch {}:\t[{}/{}]\t pixel loss: {:.6f}\t ssim loss: {:.6f}\t grad loss: {:.6f}\t total: {:.6f}".format(
					time.ctime(), e + 1, count, batches,
								  all_pixel_loss / args.log_interval,
								  all_ssim_loss / args.log_interval,
					              all_grad_loss / args.log_interval,
								  # (all_pixel_loss*0.5 + all_grad_loss + all_ssim_loss * 100) / args.log_interval
								  (all_pixel_loss * args.w_pixel + all_grad_loss*args.w_grad + all_ssim_loss * args.w_ssim) / args.log_interval
				)
				print(mesg)
				# tbar.set_description(mesg)
				Loss_pixel.append(all_pixel_loss / args.log_interval)
				Loss_ssim.append(all_ssim_loss / args.log_interval)
				Loss_grad.append(all_grad_loss / args.log_interval)
				# Loss_all.append((all_ssim_loss * 1000 + 50 * all_grad_loss + all_per_loss) / args.log_interval)
				Loss_all.append((all_pixel_loss * args.w_pixel + all_grad_loss * args.w_grad + all_ssim_loss * args.w_ssim) / args.log_interval)
				all_ssim_loss = 0.
				all_pixel_loss = 0.
				# all_per_loss = 0.
				all_grad_loss = 0.

			# if (batch + 1) % (200 * args.log_interval) == 0:                     *********************************batch_size=16
			if (batch + 1) % (784 * args.log_interval) == 0:                       #                                batch_size=4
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
				# # save loss data
				'''# pixel loss
				loss_data_pixel = np.array(Loss_pixel)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_pixel_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_pixel': loss_data_pixel})
				'''
				# pixel_ill loss
				loss_data_pixel = np.array(Loss_pixel)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_pixel_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':',
																											  '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_pixel_ill': loss_data_pixel})
				# SSIM loss
				loss_data_ssim = np.array(Loss_ssim)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_ssim_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_ssim': loss_data_ssim})
				# per loss
				# loss_data_per = np.array(Loss_per)
				# loss_filename_path = args.ssim_path[i] + '/' + "loss_per_epoch_" + str(
				# 	args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
				# 					 args.ssim_path[i] + ".mat"
				# save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				# scio.savemat(save_loss_path, {'loss_per': loss_data_per})
				# grad loss
				loss_data_grad = np.array(Loss_grad)
				loss_filename_path = args.ssim_path[i] + '/' + "loss_grad_epoch_" + str(
					args.epochs) + "_iters_" + str(count) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
									 args.ssim_path[i] + ".mat"
				save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
				scio.savemat(save_loss_path, {'loss_grad': loss_data_grad})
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

	# pixel loss
	# loss_data_pixel = np.array(Loss_pixel)
	loss_data_pixel = np.array(Loss_pixel)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_pixel_ill_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':','_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_pixel_ill': loss_data_pixel})
	# SSIM loss
	loss_data_ssim = np.array(Loss_ssim)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_ssim_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_ssim': loss_data_ssim})
	# grad loss
	loss_data_grad = np.array(Loss_grad)
	loss_filename_path = args.ssim_path[i] + '/' + "Final_loss_grad_epoch_" + str(
		args.epochs) + "_" + str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + \
						 args.ssim_path[i] + ".mat"
	save_loss_path = os.path.join(args.save_loss_dir, loss_filename_path)
	scio.savemat(save_loss_path, {'loss_grad': loss_data_grad})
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
	save_model_filename = args.ssim_path[i] + '/' "Final_epoch_" + str(args.epochs) + "_" + \
						  str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + args.ssim_path[i] + ".model"
	save_model_path = os.path.join(args.save_model_dir, save_model_filename)
	torch.save(PVTNet_model.state_dict(), save_model_path)

	print("\nDone, trained model saved at", save_model_path)
