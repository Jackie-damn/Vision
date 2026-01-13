import numpy as np

def read_npz(npz_path):
    """
    读取并打印 npz 文件内容
    """
    data = np.load(npz_path, allow_pickle=True)

    print(f"NPZ 文件路径: {npz_path}")
    print(f"包含的键 (keys): {data.files}")
    print("-" * 50)

    for key in data.files:
        value = data[key]
        print(f"Key: {key}")
        print(f"value: {value}")
        print("-" * 50)

    data.close()


if __name__ == "__main__":
    npz_file = "WSD_camera_params.npz"  # 修改为你的 npz 文件路径
    read_npz(npz_file)
