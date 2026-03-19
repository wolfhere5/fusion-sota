
class args():
	lr = 0.001 # "learning rate, default is 0.001
	# training args
	epochs =50 #"number of training epochs, default is 2".
	batch_size = 8 #"batch size for training, default is 4"
	ir_datasets = r"D:\xhl_ws\12\code\data\data-train\ir-msrs-1-1083"
	vi_datasets = r"D:\xhl_ws\12\code\data\data-train\vi-msrs-1-1083"
	# if_datasets = "D:/xhl_ws/1&2/code/data/data-train/if_shuff-odd"
	# D:\xhl - ws\code\data\data - train\ir - night
	# ir_datasets = "train/ir"
	# vi_datasets = "train/vi"
	HEIGHT = 256
	WIDTH = 256

	w_ssim = 10
	# w_pixel_1 = 20
	# w_pixel_2 =25
	# w_grad =30
	w_fre = 10
	w_delta = 5

	w_ssim_2 = 15
	w_mse = 30
	# w_l1 = 30
	w_pixel = 20
	w_grad_2 = 20

	w_denoise = 25
	w_pixel_2 =5
	# w_pixel_2 =10
	w_pixel_2 =15
	# w_pixel_2 =25
	# w_pixel_2 =35
	# w_pixel_2 =50
	# w_pixel_2 =75
	# w_pixel_2 =25
	# w_grad = 1
	# w_grad = 1
	# w_grad = 30
	# w_grad = 50
	# w_grad = 70
	w_grad = 90
	save_model_dir = "models" #"path to folder where trained model will be saved."
	save_loss_dir = "models/loss"  # "path to folder where trained model will be saved."
	save_loss_dir = "models/loss"  # "path to folder where trained model will be saved."
	# image_size = 256 #"size of training images, default is 256 X 256"
	cuda = 1 #"set it to 1 for running on GPU, 0 for CPU"
	seed = 42 #"random seed for training"
	ssim_weight = [1,10,100,1000,10000]
	ssim_path = ['1e0', '1e1', '1e2', '1e3', '1e4']


	# lr_light = 0.001  # "learning rate, default is 0.01"
	log_interval = 128 #"number of images after which the training loss is logged, default is 128"
	resume = None
	resume_auto_en = None
	resume_auto_de = None
	resume_auto_fn = None

	# for test Final_cat_epoch_9_Wed_Jan__9_04_16_28_2019_1.0_1.0.model
	model_path_gray = "./models/1e2/basic_22_pixel_35_grad_15_ssim_10_fre_5_epochs_60.model"
	model_path_rgb = "./models/1e3/basic_303_pgfd_1.0_3_delta_20_grad_30_pixel_25_fre_15_epochs_50----------------.model"
	# model_path_rgb = "./models/1e3/basic_303_10_5_90_15__delta_5_grad_90_pixel_15_fre_10_epochs_50.model"
	model_path_rgb_2 = "./models/1e3/second_pixel_20_mse_30_ssim_15_grad_20_15_epochs_60.model"


