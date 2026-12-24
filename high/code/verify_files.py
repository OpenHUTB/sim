#!/usr/bin/env python3
import os
import joblib

def check_file(filepath, description):
    """检查文件是否存在并可读取"""
    if os.path.exists(filepath):
        print(f"✓ {description}")
        print(f"  位置: {filepath}")
        if filepath.endswith('.pkl'):
            try:
                data = joblib.load(filepath)
                if isinstance(data, dict):
                    print(f"  内容: 字典，包含 {len(data)} 个条目")
                else:
                    print(f"  内容: {type(data)}")
            except Exception as e:
                print(f"  警告: 无法读取 - {e}")
        print()
        return True
    else:
        print(f"✗ {description}")
        print(f"  位置: {filepath}")
        print(f"  状态: 文件不存在")
        print()
        return False

def main():
    print("=" * 60)
    print("Kinesis 文件验证")
    print("=" * 60)
    print()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    results = []

    # 检查 SMPL 模型
    results.append(check_file(
        os.path.join(base_dir, "data/smpl/SMPL_NEUTRAL.pkl"),
        "SMPL 模型 (SMPL_NEUTRAL.pkl)"
    ))

    # 检查 KIT 训练数据
    results.append(check_file(
        os.path.join(base_dir, "data/kit_train_motion_dict.pkl"),
        "KIT 训练数据 (kit_train_motion_dict.pkl)"
    ))

    # 检查 KIT 测试数据
    results.append(check_file(
        os.path.join(base_dir, "data/kit_test_motion_dict.pkl"),
        "KIT 测试数据 (kit_test_motion_dict.pkl)"
    ))

    # 检查初始姿态
    results.append(check_file(
        os.path.join(base_dir, "data/initial_pose/initial_pose_train.pkl"),
        "训练集初始姿态 (initial_pose_train.pkl)"
    ))

    results.append(check_file(
        os.path.join(base_dir, "data/initial_pose/initial_pose_test.pkl"),
        "测试集初始姿态 (initial_pose_test.pkl)"
    ))

    # 检查预训练模型
    results.append(check_file(
        os.path.join(base_dir, "data/trained_models/kinesis-moe-imitation/model.pth"),
        "MoE 模仿模型 (model.pth)"
    ))

    results.append(check_file(
        os.path.join(base_dir, "data/trained_models/kinesis-target-goal-reach/model.pth"),
        "目标到达模型 (model.pth)"
    ))

    # 检查 XML 配置
    results.append(check_file(
        os.path.join(base_dir, "data/xml/myolegs.xml"),
        "MuJoCo XML 配置 (myolegs.xml)"
    ))

    print("=" * 60)
    if all(results):
        print("✓ 所有必需文件都已就绪！")
        print("您现在可以运行Kinesis了。")
    else:
        print("✗ 部分文件缺失，请完成下载。")
        print(f"完成度: {sum(results)}/{len(results)} ({sum(results)/len(results)*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    main()