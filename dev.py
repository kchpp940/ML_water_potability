#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent
REQUIRED_MODEL_FILES = [
    "MLmodel",
    "model.pkl",
    "conda.yaml",
    "python_env.yaml",
    "requirements.txt",
    "feature_stats.json",
]
DEFAULT_SAMPLE = {
    "ph": 7.0,
    "Hardness": 196.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 330.0,
    "Conductivity": 400.0,
    "Organic_carbon": 15.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 4.0,
}


def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_success(msg):
    print(f"  ✅ {msg}")


def print_warning(msg):
    print(f"  ⚠️  {msg}")


def print_error(msg):
    print(f"  ❌ {msg}")


def print_info(msg):
    print(f"  ℹ️  {msg}")


def print_cmd(msg):
    print(f"     $ {msg}")


def cmd_check_deps(args):
    print_header("依赖检查")
    req_file = PROJECT_ROOT / "requirements.txt"

    if not req_file.exists():
        print_error(f"找不到 requirements.txt: {req_file}")
        return 1

    with open(req_file) as f:
        requirements = [
            line.strip() for line in f if line.strip() and not line.startswith("#")
        ]

    missing = []
    installed = []

    for req in requirements:
        pkg_name = req.split("==")[0].split("[")[0]
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "show", pkg_name],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                installed.append(pkg_name)
            else:
                missing.append(req)
        except Exception:
            missing.append(req)

    print_info(f"共检查 {len(requirements)} 个依赖")
    print_success(f"已安装: {len(installed)} 个")

    if missing:
        print_error(f"缺失: {len(missing)} 个")
        for pkg in missing:
            print(f"     - {pkg}")
        print("\n  安装命令:")
        print_cmd(f"pip install -r {req_file}")
        return 1
    else:
        print_success("所有依赖已安装完成")
        return 0


def cmd_check_model(args):
    print_header("模型目录检查")
    model_dir = PROJECT_ROOT / "model_for_production"

    if not model_dir.exists():
        print_error(f"模型目录不存在: {model_dir}")
        print("\n  请执行以下操作之一:")
        print_cmd("python modeling/ml_model_dev.py           # 训练模型")
        print_cmd("python get_model_for_production.py          # 从 MLflow 导出最新模型")
        return 1

    print_success(f"模型目录存在: {model_dir}")

    existing_files = set(os.listdir(model_dir))
    missing_files = []

    for req_file in REQUIRED_MODEL_FILES:
        if req_file in existing_files:
            print_success(f"找到文件: {req_file}")
        else:
            missing_files.append(req_file)
            print_error(f"缺失文件: {req_file}")

    if missing_files:
        print_error(f"缺失 {len(missing_files)} 个必要文件")
        return 1
    else:
        print_success("模型目录检查通过")
        return 0


def cmd_start_info(args):
    print_header("FastAPI 启动参数提示")

    print_info("开发模式启动 (自动重载):")
    print_cmd("uvicorn app:app --reload --host 0.0.0.0 --port 5000")

    print_info("\n启动后访问:")
    print("     API 文档:     http://localhost:5000/docs")
    print("     健康检查:     http://localhost:5000/info")
    print("     预测接口:     POST http://localhost:5000/predict")

    print_info("\n测试预测接口:")
    print_cmd("python test_post_request.py")
    print_cmd("python dev.py send-request")

    return 0


def cmd_send_request(args):
    print_header("默认预测样本请求")

    try:
        import requests
    except ImportError:
        print_error("缺少 requests 库，请先安装依赖")
        print_cmd("pip install requests")
        return 1

    url = f"http://{args.host}:{args.port}/predict"

    print_info(f"请求地址: {url}")
    print_info(f"请求数据: {json.dumps(DEFAULT_SAMPLE, indent=2)}")

    try:
        response = requests.post(
            url,
            json=DEFAULT_SAMPLE,
            headers={"Content-Type": "application/json"},
            timeout=10,
        )

        if response.status_code == 200:
            print_success(f"响应状态码: {response.status_code}")
            result = response.json()
            print_success(f"预测结果: {json.dumps(result, indent=2)}")

            potability = result.get("Potability")
            if potability == 1:
                print_info("结论: 可饮用 (Potable)")
            else:
                print_info("结论: 不可饮用 (Not Potable)")
            return 0
        else:
            print_error(f"响应状态码: {response.status_code}")
            print_error(f"响应内容: {response.text}")
            return 1

    except requests.exceptions.ConnectionError:
        print_error("连接失败，请确认 FastAPI 服务已启动")
        print_info("启动命令: uvicorn app:app --reload --host 0.0.0.0 --port 5000")
        return 1
    except Exception as e:
        print_error(f"请求失败: {str(e)}")
        return 1


def cmd_troubleshoot(args):
    print_header("常见失败原因说明")

    issues = [
        {
            "symptom": "ModuleNotFoundError: No module named 'xxx'",
            "cause": "Python 依赖未安装或版本不匹配",
            "solution": "pip install -r requirements.txt",
        },
        {
            "symptom": "mlflow.exceptions.MlflowException: Could not find model",
            "cause": "model_for_production 目录不存在或模型文件不完整",
            "solution": "1. 检查模型目录: python dev.py check-model\n"
            "        2. 训练模型: python modeling/ml_model_dev.py\n"
            "        3. 导出模型: python get_model_for_production.py",
        },
        {
            "symptom": "Connection refused / 无法连接到端口 5000",
            "cause": "FastAPI 服务未启动或端口被占用",
            "solution": "1. 启动服务: uvicorn app:app --reload --host 0.0.0.0 --port 5000\n"
            "        2. 检查端口占用: lsof -i :5000",
        },
        {
            "symptom": "OSError: [Errno 48] Address already in use",
            "cause": "端口 5000 已被其他进程占用",
            "solution": "1. 查找占用进程: lsof -ti :5000 | xargs kill\n"
            "        2. 或使用其他端口: uvicorn app:app --port 5001",
        },
    ]

    for i, issue in enumerate(issues, 1):
        print(f"\n  {i}. 问题现象: {issue['symptom']}")
        print(f"     可能原因: {issue['cause']}")
        print(f"     解决方法: {issue['solution']}")

    print("\n" + "=" * 60)
    print_info("快速诊断命令:")
    print_cmd("python dev.py check-deps")
    print_cmd("python dev.py check-model")
    print_cmd("python dev.py doctor")
    print("=" * 60)

    return 0


def cmd_doctor(args):
    print_header("项目健康检查 (Doctor)")

    all_passed = True

    print("\n  [1/5] 检查依赖...")
    if cmd_check_deps(args) != 0:
        all_passed = False

    print("\n  [2/5] 检查模型...")
    if cmd_check_model(args) != 0:
        all_passed = False

    print("\n  [3/5] 启动参数提示...")
    cmd_start_info(args)

    print("\n  [4/5] 默认预测请求...")
    print_info("服务启动后可发送测试请求:")
    print_cmd("python dev.py send-request")
    print_info("或使用项目原有脚本:")
    print_cmd("python test_post_request.py")

    print("\n  [5/5] 常见故障排查...")
    print_info("遇到问题时查看:")
    print_cmd("python dev.py troubleshoot")

    print("\n" + "=" * 60)
    if all_passed:
        print_success("依赖和模型检查通过！项目已准备就绪")
        print_info("完整工作流:")
        print_cmd("uvicorn app:app --reload --host 0.0.0.0 --port 5000")
        print_cmd("python dev.py send-request")
    else:
        print_warning("依赖或模型检查未通过，请根据上述提示修复")
        print_info("查看常见问题: python dev.py troubleshoot")
    print("=" * 60)

    return 0 if all_passed else 1


def main():
    parser = argparse.ArgumentParser(
        description="ML Water Potability - 开发者命令入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python dev.py doctor              # 运行所有检查
  python dev.py check-deps          # 检查依赖
  python dev.py check-model         # 检查模型
  python dev.py start-info          # 显示启动命令
  python dev.py send-request        # 发送测试请求
  python dev.py troubleshoot        # 常见问题排查
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    subparsers.add_parser("check-deps", help="检查 Python 依赖").set_defaults(func=cmd_check_deps)
    subparsers.add_parser("check-model", help="检查模型目录").set_defaults(func=cmd_check_model)
    subparsers.add_parser("start-info", help="显示 FastAPI 启动参数").set_defaults(func=cmd_start_info)

    parser_req = subparsers.add_parser("send-request", help="发送默认预测请求")
    parser_req.add_argument("--host", default="0.0.0.0", help="API 主机地址")
    parser_req.add_argument("--port", type=int, default=5000, help="API 端口")
    parser_req.set_defaults(func=cmd_send_request)

    subparsers.add_parser("troubleshoot", help="常见失败原因说明").set_defaults(func=cmd_troubleshoot)
    subparsers.add_parser("doctor", help="一键健康检查").set_defaults(func=cmd_doctor)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
