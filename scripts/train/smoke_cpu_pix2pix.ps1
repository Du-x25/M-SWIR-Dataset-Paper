param(
    [string]$Band = "1",
    [string]$NetG = "unet_256",
    [string]$Name = "smoke_pix2pix_swir2rgb_band1_cpu",
    [int]$MaxDatasetSize = 8
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$Pix2PixRoot = Join-Path $RepoRoot "external\pytorch-CycleGAN-and-pix2pix"

python (Join-Path $Pix2PixRoot "train.py") `
    --dataroot (Join-Path $RepoRoot "data\processed\tasks\swir2rgb_band$Band") `
    --checkpoints_dir (Join-Path $RepoRoot "artifacts\checkpoints") `
    --name $Name `
    --model pix2pix `
    --netG $NetG `
    --direction AtoB `
    --input_nc 3 `
    --output_nc 3 `
    --load_size 256 `
    --crop_size 256 `
    --batch_size 1 `
    --n_epochs 1 `
    --n_epochs_decay 0 `
    --max_dataset_size $MaxDatasetSize `
    --display_id -1 `
    --gpu_ids -1 `
    --save_epoch_freq 1 `
    --num_threads 0
