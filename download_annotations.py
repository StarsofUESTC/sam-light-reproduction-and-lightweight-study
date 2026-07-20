import os
import urllib.request
import sys

def download_file(url, dest):
    """下载文件并显示进度"""
    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(downloaded * 100 / total_size, 100)
        sys.stdout.write(f"\r  进度: {percent:.1f}% ({downloaded//1024//1024}MB / {total_size//1024//1024}MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=report_progress)
    print()  # 换行

def main():
    # 确保目标目录存在
    os.makedirs("data/annotations", exist_ok=True)

    # COCO 2017 训练集标注文件（三个主要文件）
    files = {
        "captions_train2017.json": "http://images.cocodataset.org/annotations/captions_train2017.json",
        "instances_train2017.json": "http://images.cocodataset.org/annotations/instances_train2017.json",
        "person_keypoints_train2017.json": "http://images.cocodataset.org/annotations/person_keypoints_train2017.json"
    }

    print("=== 开始下载 COCO 标注文件 ===")
    for name, url in files.items():
        dest_path = os.path.join("data/annotations", name)
        if os.path.exists(dest_path):
            print(f"[跳过] {name} 已存在")
            continue
        print(f"[下载] {name} ...")
        try:
            download_file(url, dest_path)
            print(f"[完成] {name}")
        except Exception as e:
            print(f"[错误] 下载 {name} 失败: {e}")
            print(f"请手动访问以下链接下载并放入 data/annotations/: {url}")

    print("\n=== 所有文件准备就绪 ===")

if __name__ == "__main__":
    main()