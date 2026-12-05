"""下载固定版本的 PushT 示范，核对帧对齐并生成训练缓存。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import cv2
import gymnasium as gym
import numpy as np
import pyarrow.parquet as pq

from evaluate import ENV_ID, new_directory, write_json

DATASET = "lerobot/pusht"
REVISION = "7628202a2180972f291ba1bc6723834921e72c19"
DEFAULT_ROOT = Path("data/pusht") / REVISION
INFO = "meta/info.json"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"
ROWS = "data/chunk-000/file-000.parquet"
VIDEO = "videos/observation.image/chunk-000/file-000.mp4"
FILES = {
    INFO: "0b46becc21ad92b117da1e95daf44110bb21d0bde75638b4ad167c8ccd959d38",
    EPISODES: "bc1226f33d3d1635ec1954f9942073709be8e106fde5f4f16b9d52edc4e0ebc4",
    ROWS: "9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01",
    VIDEO: "f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_files(root):
    for name, expected in FILES.items():
        path = root / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
            print(f"下载 {name}", flush=True)
            # 下载完整且校验通过后才放到最终文件名，支持中断后重试。
            with tempfile.TemporaryDirectory(dir=path.parent) as work:
                partial = Path(work) / path.name
                with urlopen(url, timeout=90) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
                require(sha256(partial) == expected, f"下载内容校验失败：{name}")
                partial.replace(path)
        require(sha256(path) == expected, f"本地源文件校验失败：{path}")


def prepare(root):
    fetch_files(root)
    cache = root / "prepared"
    if cache.exists():
        return cache
    info = json.loads((root / INFO).read_text(encoding="utf-8"))
    total, fps = info["total_frames"], info["fps"]
    shape = tuple(info["features"]["observation.image"]["shape"])
    rows = pq.read_table(root / ROWS)
    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "length"]
    columns += [f"videos/observation.image/{key}" for key in ("from_timestamp", "to_timestamp")]
    episodes = sorted(pq.read_table(root / EPISODES, columns=columns).to_pylist(),
                      key=lambda row: row["dataset_from_index"])
    require(rows.num_rows == total and len(episodes) == info["total_episodes"], "数据规模不符")
    require(np.array_equal(rows["index"].to_numpy(), np.arange(total)), "全局帧号不连续")
    episode_ids = rows["episode_index"].to_numpy()
    frame_ids = rows["frame_index"].to_numpy()
    timestamps = rows["timestamp"].to_numpy()
    done = rows["next.done"].to_numpy()
    success = rows["next.success"].to_numpy()
    state = np.asarray(rows["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(rows["action"].to_pylist(), dtype=np.float32)
    for values in (state, action):
        require(values.shape == (total, 2) and np.isfinite(values).all(), "坐标无效")
        require(((0 <= values) & (values <= 512)).all(), "坐标超出 512×512 仿真空间")

    boundaries = []
    cursor = 0
    for episode in episodes:
        episode_id = episode["episode_index"]
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        length = episode["length"]
        prefix = "videos/observation.image/"
        video_limits = [episode[prefix + "from_timestamp"], episode[prefix + "to_timestamp"]]
        # 当前固定版本只有一个视频。验证文件时间轴与 Parquet 全局帧号一一对应。
        require(start == cursor and end - start == length > 0, f"回合 {episode_id} 的范围无效")
        require(np.allclose(np.asarray(video_limits) * fps, [start, end], atol=1e-5, rtol=0),
                f"回合 {episode_id} 的视频时间轴有偏移")
        require((episode_ids[start:end] == episode_id).all(), f"回合 {episode_id} 的 ID 不符")
        frame_range = np.arange(length)
        require(np.array_equal(frame_ids[start:end], frame_range), f"回合 {episode_id} 的帧序号无效")
        require(np.allclose(timestamps[start:end], frame_range / fps, atol=3e-6, rtol=0),
                f"回合 {episode_id} 的时间戳有偏移")
        # 边界取 episode 元数据。原始 next.done 可能连续多帧为真。
        boundaries.append({"episode_id": episode_id, "start": start, "end": end,
                           "video_start_sec": video_limits[0], "video_end_sec": video_limits[1],
                           "done_frames": int(done[start:end].sum()), "last_success": bool(success[end - 1])})
        cursor = end
    require(cursor == total and len(set(episode_ids)) == len(episodes), "回合范围未完整覆盖数据")

    with tempfile.TemporaryDirectory(dir=root) as work:
        staging = new_directory(Path(work) / "prepared")
        mmap = np.lib.format.open_memmap(staging / "rgb.npy", mode="w+", dtype=np.uint8,
                                        shape=(total, *shape))
        capture = cv2.VideoCapture(str(root / VIDEO), cv2.CAP_FFMPEG)
        try:
            require(capture.isOpened() and np.isclose(capture.get(cv2.CAP_PROP_FPS), fps), "视频无法读取或帧率错误")
            # 顺序解码压缩视频，避免对回合边界逐次 seek 造成取错帧。
            for index in range(total):
                ok, frame = capture.read()
                require(ok and frame.shape == shape, f"视频帧 {index} 不存在或尺寸错误")
                mmap[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            require(not capture.read()[0], "视频包含数据表以外的帧")
            mmap.flush()
        finally:
            capture.release()
            del mmap  # Windows 上解除文件映射后才可重命名目录。
        np.save(staging / "state.npy", state, allow_pickle=False)
        np.save(staging / "action.npy", action, allow_pickle=False)
        np.save(staging / "episode_ids.npy", episode_ids, allow_pickle=False)
        write_json(staging / "manifest.json", {
            "dataset": DATASET, "revision": REVISION, "file_sha256": FILES,
            "fps": fps, "rgb_shape": [total, *shape], "episodes": boundaries,
        })
        staging.rename(cache)
    return cache


def inspect(cache, out_dir):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    rgb = np.load(cache / "rgb.npy", mmap_mode="r")
    state, action = [(np.load(cache / f"{name}.npy")) for name in ("state", "action")]
    env = gym.make(ENV_ID, obs_type="pixels_agent_pos")
    try:
        observation, _ = env.reset(seed=0)
        require(observation["pixels"].shape == rgb.shape[1:], "示范和环境的 RGB 形状不同")
    finally:
        env.close()
    report = {
        "dataset": manifest["dataset"], "revision": manifest["revision"], "fps": manifest["fps"],
        "episode_count": len(manifest["episodes"]), "frame_count": len(rgb),
        "rgb_shape_per_frame": list(rgb.shape[1:]), "rgb_dtype": str(rgb.dtype),
        "rgb_range": [int(rgb.min()), int(rgb.max())], "color_order": "RGB",
        "world_coordinates": "x right, y down in the 512 x 512 simulator space",
        "state": {"shape": [2], "dtype": str(state.dtype), "min": state.min(0).tolist(), "max": state.max(0).tolist()},
        "action": {"shape": [2], "dtype": str(action.dtype), "min": action.min(0).tolist(), "max": action.max(0).tolist()},
        "episodes": [],
        "env_observation": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                            for key, value in observation.items()},
    }
    for episode in manifest["episodes"][:3]:
        first = episode["start"]
        x, y = np.clip(np.rint(state[first] * rgb.shape[1] / 512).astype(int), 0, rgb.shape[1] - 1)
        report["episodes"].append({**episode, "first_state": state[first].tolist(),
                                   "first_action": action[first].tolist(),
                                   "rgb_at_pusher": rgb[first, y, x].tolist()})
        path = out_dir / f"episode-{episode['episode_id']}-first.png"
        require(cv2.imwrite(str(path), cv2.cvtColor(rgb[first], cv2.COLOR_RGB2BGR)), f"无法写入 {path}")
    write_json(out_dir / "inspection.json", report)
    print(f"{report['episode_count']} episodes, {len(rgb)} frames, {rgb.shape[1:]} RGB at {report['fps']} Hz")
    print((out_dir / "inspection.json").resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cache = prepare(args.data_root)
    inspect(cache, new_directory(args.out_dir))


if __name__ == "__main__":
    main()
