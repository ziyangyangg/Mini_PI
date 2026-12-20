"""Collect two expert demonstrations per native Reacher reset and preserve both successes and
failures.
"""

import json
from pathlib import Path

from mini_pi.autodiff import np
from mini_pi.episode_data import annotate_episode, collect_episode, split_by_origin
from mini_pi.reacher_simulator import open_reacher


def main():
    """Save raw sensor arrays and controls in NPZ files, with split membership and skill intervals
    in JSON.
    """
    folder = Path(__file__).parent / "data/reacher"
    folder.mkdir(parents=True, exist_ok=True)
    env = open_reacher()
    episodes = []
    try:
        for i in range(48):
            for elbow in (1, -1):
                # The same reset seed supplies both solutions for one goal. Keep that pair
                # together.
                episode = collect_episode("Reacher-v5", 8400 + i, env=env, elbow=elbow)
                episodes.append(episode)
            if i % 8 == 0:
                print(i + 1, "个原生场景", episode.rgb.shape, float(episode.rgb.std()), flush=True)
    finally:
        env.close()
    manifest = []
    for split, items in split_by_origin(episodes, 1701).items():
        print(split, len(items), sum(episode.succeeded for episode in items))
        for trajectory in items:
            np.savez_compressed(
                folder / (trajectory.episode_id + ".npz"),
                rgb=trajectory.rgb,
                state=trajectory.state,
                controls=trajectory.controls,
                time=trajectory.time_seconds,
            )
            manifest.append(
                dict(
                    id=trajectory.episode_id,
                    group=trajectory.group_id,
                    split=split,
                    instruction=trajectory.instruction,
                    success=trajectory.succeeded,
                    segments=[vars(s) for s in annotate_episode(trajectory)],
                )
            )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
