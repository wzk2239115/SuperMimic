"""Compile a task sentence to a bounded specification, without executing generated code."""

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from urllib.request import Request, urlopen

KINDS = ("stairs_up", "stairs_down", "grass_up", "grass_down")
EXAMPLE = "Q1 上下楼梯，跑上和跑下草坡，最后用没见过的混合路线验收。"


@dataclass(frozen=True)
class Task:
  skills: tuple[str, ...]
  stairs_speed: float = 0.35
  run_speed: float = 0.95

  def __post_init__(self):
    if (
      not self.skills
      or any(s not in KINDS for s in self.skills)
      or len(set(self.skills)) != len(self.skills)
    ):
      raise ValueError("任务必须包含支持的地形，每种只列一次")
    for v in (self.stairs_speed, self.run_speed):
      if type(v) not in (float, int) or not math.isfinite(v) or not 0.1 <= v <= 2.0:
        raise ValueError("目标速度应在 0.1 至 2.0 m/s 之间")


# Consume the whole instruction. Unknown constraints must never disappear silently.
PHRASES = {
  "上下楼梯|上楼梯和下楼梯|上楼和下楼|上(?:、|和)下楼梯": KINDS[:2],
  "上楼梯|上楼|上台阶": KINDS[:1],
  "下楼梯|下楼|下台阶": KINDS[1:2],
  "跑上下草坡|跑上和跑下草坡|跑上跑下草坡|跑草坡上下坡|跑上、下草坡": KINDS[2:],
  "跑上(?:草地的)?(?:小草坡|草坡|小坡)|跑上草地斜坡": KINDS[2:3],
  "跑下(?:草地的)?(?:小草坡|草坡|小坡)|跑下草地斜坡": KINDS[3:],
}
FILLER = re.compile(
  r"(?:[，。、,;；\s]+|q1|让|机器人|训练|学习|练习|完成|并且|并|再|和|然后|以及|最后|在|用|通过|到|从|没见过的|未见过的|未见|全新|混合路线|验收|测试|上进行)",
  re.I,
)


def compile_task(sentence: str) -> Task:
  text = sentence.strip()
  skills = []
  while text:
    for pattern, kinds in PHRASES.items():
      if match := re.match(pattern, text):
        skills.extend(kinds)
        break
    else:
      match = FILLER.match(text)
      if not match:
        raise ValueError(
          f"无法完整解析「{text}」。支持示例：{EXAMPLE} 可用 --spec 指定结构化任务，或选择 --llm。"
        )
    text = text[match.end() :]
  return Task(tuple(dict.fromkeys(skills)))


def from_spec(obj):
  if (
    not isinstance(obj, dict)
    or set(obj) - {"skills", "stairs_speed", "run_speed"}
    or not isinstance(obj.get("skills"), list)
  ):
    raise ValueError("任务定义需要 skills 数组，可选 stairs_speed 和 run_speed")
  return Task(**{**obj, "skills": tuple(obj["skills"])})


def compile_with_llm(sentence):
  """Use an explicitly configured chat-completions endpoint once on the launcher."""
  endpoint = os.environ["Q1_TASK_LLM_URL"]
  headers = {"Content-Type": "application/json"}
  if token := os.getenv("Q1_TASK_LLM_KEY"):
    headers["Authorization"] = f"Bearer {token}"
  guide = (
    f"Compile a robot instruction into JSON only. Example: {json.dumps(asdict(Task(KINDS)))}. "
    "skills lists requested stair ascent/descent and running up/down grassy slopes. Speeds are m/s. "
    "Training uses separate terrain sections; evaluation mixes them and finishes stopped. "
    "Return an error field for unsupported requirements, incl. turns, jumps, or new terrain. Never drop constraints."
  )
  body = dict(
    model=os.environ["Q1_TASK_LLM_MODEL"],
    temperature=0,
    messages=[dict(role="system", content=guide), dict(role="user", content=sentence)],
  )
  with urlopen(
    Request(endpoint, data=json.dumps(body).encode(), headers=headers), timeout=45
  ) as response:
    obj = json.loads(json.load(response)["choices"][0]["message"]["content"])
  return from_spec(obj)
