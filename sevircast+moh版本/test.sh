#!/bin/bash
#SBATCH -p GPUFEE08               # 指定分区
#SBATCH --gres=gpu:1              # 请求 1 个 GPU
#SBATCH --constraint=Python       # 指定约束条件为 Python
#SBATCH --job-name=my_job         # 指定作业名称


# 禁止默认日志文件生成
#SBATCH -o /dev/null              # 丢弃标准输出日志
#SBATCH -e /dev/null              # 丢弃标准错误日志

# 定义主日志目录
MAIN_LOG_DIR=~/sevircast/ptlogs

# 定义以作业号命名的子目录路径
JOB_LOG_DIR=${MAIN_LOG_DIR}/${SLURM_JOB_ID}

# 创建以作业号命名的目录
mkdir -p $JOB_LOG_DIR

# 重定向标准输出和标准错误日志
exec > >(tee -a ${JOB_LOG_DIR}/output.log)
exec 2> >(tee -a ${JOB_LOG_DIR}/error.log >&2)

# 记录开始时间
START_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "Job started at: $START_TIME"

# 环境配置
# 激活 conda 环境
source ~/.bashrc
conda activate sevircast

# 打印调试信息
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job Name: ${SLURM_JOB_NAME}"
echo "Logs are being saved to: $JOB_LOG_DIR"

# 运行 Python 脚本
python scripts/eval_sevir.py --max_samples=100
# python wavecast/scripts/forecast_demo.py
# python myldcast/scripts/eval_genforecast.py


# 记录结束时间
END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "Job ended at: $END_TIME"

# 计算持续时间
DURATION=$(date -u -d "$END_TIME - $START_TIME" +"%H:%M:%S")
echo "Job duration: $DURATION"