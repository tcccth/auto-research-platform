#!/usr/bin/env python3
"""
hermes_audit_loop.py
将 Hermes、Auditor 和 AI Scientist 连接成完整的多轮实验循环

使用方式：
    python hermes_audit_loop.py --workshop-file path/to/workshop.md --rounds 5
"""

import subprocess
import json
import time
import sys
import os
import platform
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s'
)
logger = logging.getLogger('HermesAuditLoop')


class HermesAuditLoop:
    """多轮实验循环控制器"""
    
    def __init__(self, workspace_root: str = "~/research_platform", 
                 ai_scientist_root: str = "~/ai-scientist-v2"):
        self.workspace_root = Path(workspace_root).expanduser()
        self.ai_scientist_root = Path(ai_scientist_root).expanduser()
        
        self.completed_dir = self.workspace_root / "workspace" / "completed"
        self.tasks_dir = self.workspace_root / "tasks"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        
        self.round_num = 0
        self.max_rounds = 5
        self.tasks_submitted =[]
        self.tasks_audit_results = {}
    
    def save_environment_snapshot(self, session_id: str, task_config: Dict):
        """保存当前实验 Loop 的环境快照"""
        sessions_dir = self.workspace_root / "workspace" / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        
        env_info = {
            "session_id": session_id,
            "model": task_config.get("model", "openai-compatible/qwen-plus"),
            "python": sys.version.split(' ')[0],
            "os": platform.platform(),
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "unknown"),
            "platform_version": "0.1",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "openalex_enabled": task_config.get("constraints", {}).get("paper_search_backend") == "openalex",
            "workshop_file": task_config.get("workshop_file")
        }
        
        env_file = sessions_dir / f"{session_id}_environment.json"
        with open(env_file, "w", encoding="utf-8") as f:
            json.dump(env_info, f, indent=2, ensure_ascii=False)
            
        logger.info(f"📸 环境快照已保存至: {env_file}")

    def submit_task(self, task_id: str, task_config: Dict) -> bool:
        """提交任务到队列"""
        logger.info(f"📤 提交任务: {task_id}")
        task_file = self.tasks_dir / f"{task_id}.json"
        
        try:
            with open(task_file, 'w', encoding='utf-8') as f:
                json.dump(task_config, f, indent=2, ensure_ascii=False)
            
            result = subprocess.run(["python", str(self.workspace_root / "tools" / "research_submit.py"), "--task", str(task_file)],
                capture_output=True, text=True, timeout=30
            )
            
            if result.returncode == 0:
                logger.info(f"✅ 任务已提交: {task_id}")
                self.tasks_submitted.append(task_id)
                return True
            else:
                logger.error(f"❌ 提交失败: {result.stderr}")
                return False
        except Exception as e:
            logger.error(f"❌ 提交异常: {e}")
            return False
    
    def wait_for_completion(self, task_id: str, timeout: int = 600) -> bool:
        """等待任务完成"""
        logger.info(f"⏳ 等待任务完成: {task_id} (超时: {timeout}s)")
        
        completed_result = self.completed_dir / task_id / "result.json"
        failed_result = self.workspace_root / "workspace" / "failed" / task_id / "result.json"
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if completed_result.exists():
                logger.info(f"✅ 任务完成: {task_id}")
                return True
            if failed_result.exists():
                logger.error(f"❌ 任务失败: {task_id}")
                return True
            
            time.sleep(1)
            elapsed = int(time.time() - start_time)
            if elapsed > 0 and elapsed % 30 == 0:
                logger.info(f"⏳ 继续等待... ({elapsed}s)")
        
        logger.error(f"❌ 任务超时: {task_id}")
        return False
    
    def run_worker_once(self) -> bool:
        """运行一次 AI Scientist worker"""
        logger.info("🧑‍🔬 启动 AI Scientist worker...")
        try:
            result = subprocess.run(
                ["python", str(self.workspace_root / "workers" / "ai_scientist_worker.py")],
                capture_output=True, text=True, timeout=1900
            )
            if result.returncode == 0:
                logger.info("✅ Worker 执行完成")
                return True
            logger.error(f"❌ Worker 执行失败: {result.stderr}")
            return False
        except Exception as e:
            logger.error(f"❌ Worker 异常: {e}")
            return False
    
    def audit_task(self, task_id: str, workshop_path: str = "") -> Optional[Dict]:
        """调用 LLM 审计任务结果"""
        logger.info(f"🔍 审计任务: {task_id}")
        try:
            cmd =[
                "python", str(self.workspace_root / "tools" / "research_audit.py"),
                "--task-id", task_id, 
                "--save-audit"
            ]
            # 必须把 workshop 的路径传给 auditor，否则大模型不知道目标是什么！
            if workshop_path:
                cmd.extend(["--workshop-file", workshop_path])

            result = subprocess.run(
                cmd, capture_output=True, text=True, 
                timeout=120  # LLM 请求时间较长，放宽到 120 秒
            )
            
            if result.returncode != 0:
                logger.error(f"❌ 审计脚本执行失败: {result.stderr}")
                return None
            
            audit_file = self.completed_dir / task_id / "audit.json"
            if not audit_file.exists():
                audit_file = self.workspace_root / "workspace" / "failed" / task_id / "audit.json"
                
            if audit_file.exists():
                with open(audit_file, 'r', encoding='utf-8') as f:
                    audit = json.load(f)
                
                logger.info(f"✅ 审计完成")
                logger.info(f"   审计状态: {audit.get('audit_status')} | 想法数: {audit.get('ideas_count', 0)}")
                logger.info(f"   质量得分: {audit.get('ideas_quality_score', 0):.2f}")
                logger.info(f"   系统建议: {audit.get('recommendation')}")
                logger.info(f"   判定原因: {audit.get('reason')}")
                return audit
            else:
                logger.error("❌ 未找到 audit.json 文件")
                return None
        except Exception as e:
            logger.error(f"❌ 审计异常: {e}")
            return None
    
    def decide_next_action(self, task_id: str, audit: Dict) -> str:
        recommendation = audit.get("recommendation", "halt")
        reason = audit.get("reason", "")
        if recommendation == "retry":
            logger.warning(f"🔄 Verifier 建议重试: {reason}")
            return "retry"
        if recommendation == "continue":
            logger.info(f"▶️  Verifier 建议继续: {reason}")
            return "continue"
        logger.info(f"🛑 Verifier 建议停止: {reason}")
        return "halt"
    
    def run_experiment_loop(self, workshop_file: str, max_rounds: int = 5):
        """运行完整的多轮实验循环"""
        self.max_rounds = max_rounds
        workshop_path = Path(workshop_file).expanduser()
        
        if not workshop_path.exists():
            logger.error(f"❌ Workshop 文件不存在: {workshop_path}")
            return False
            
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存快照
        base_config = {
            "model": "openai-compatible/qwen-plus",
            "constraints": {"paper_search_backend": "openalex"},
            "workshop_file": str(workshop_path)
        }
        self.save_environment_snapshot(session_id, base_config)
        
        logger.info("="*70)
        logger.info("🚀 启动自动化实验循环 (Hermes Loop with LLM Judge)")
        logger.info(f"   Session ID: {session_id}")
        logger.info(f"   Workshop: {workshop_path}")
        logger.info(f"   最大轮数: {max_rounds}")
        logger.info("="*70)
        
        converged = False
        
        for round_num in range(max_rounds):
            self.round_num = round_num
            attempt_number = 0 
            
            logger.info(f"\n🔄 进入轮次 Round {round_num + 1}/{max_rounds}")
            logger.info("-"*70)
            
            while True:
                current_task_id = f"loop_{session_id}_r{round_num:02d}_a{attempt_number}"
                task_config = {
                    "task_id": current_task_id,
                    "round": round_num,
                    "attempt_number": attempt_number,
                    "objective": f"Generate research ideas for round {round_num}.",
                    "ai_scientist_root": str(self.ai_scientist_root),
                    "workshop_file": str(workshop_path),
                    "model": "openai-compatible/qwen-plus",
                    "max_num_generations": 1,
                    "num_reflections": 3,
                    "constraints": {
                        "max_runtime_minutes": 30,
                        "allow_semantic_scholar": False,
                        "paper_search_backend": "openalex"
                    },
                    "timestamp": datetime.now().isoformat()
                }
                
                if not self.submit_task(current_task_id, task_config):
                    converged = True; break
                
                if not self.run_worker_once():
                    converged = True; break
                
                if not self.wait_for_completion(current_task_id):
                    converged = True; break
                
                # 关键：传入 str(workshop_path)
                audit = self.audit_task(current_task_id, workshop_path=str(workshop_path))
                if audit is None:
                    converged = True; break
                
                self.tasks_audit_results[current_task_id] = audit
                action = self.decide_next_action(current_task_id, audit)
                
                if action == "retry":
                    if attempt_number >= 3:
                        logger.error(f"❌ 连续重试到达上限(3次)，放弃本轮，中止循环。")
                        converged = True
                        break
                    logger.warning(f"🔄 准备发起重试... (即将在本轮进行第 {attempt_number + 1} 次重试)")
                    attempt_number += 1
                    time.sleep(2)
                    continue
                elif action == "continue":
                    logger.info("➡️  本轮目标达成，准备进入下一轮...")
                    break
                elif action == "halt":
                    logger.info("🛑 系统判定收敛或出现不可恢复异常，停止所有循环。")
                    converged = True
                    break
            
            if converged:
                break
                
        self.generate_final_report()
        return converged
    
    def generate_final_report(self):
        logger.info("\n" + "="*70)
        logger.info("📊 实验循环完成！最终报告")
        logger.info("="*70)
        logger.info(f"\n共提交任务数: {len(self.tasks_submitted)}")
        
        valid_tasks =[t for t in self.tasks_submitted if t in self.tasks_audit_results and self.tasks_audit_results[t].get("audit_status") in {"passed", "warning"}]
        logger.info(f"有效(Success/Warning)任务数: {len(valid_tasks)}")
        
        total_ideas = sum(self.tasks_audit_results[t].get('ideas_count', 0) for t in self.tasks_submitted if t in self.tasks_audit_results)
        logger.info(f"总计生成 Idea 数量: {total_ideas}")
        
        avg_quality = sum(self.tasks_audit_results[t].get('ideas_quality_score', 0) for t in valid_tasks if t in self.tasks_audit_results) / len(valid_tasks) if valid_tasks else 0
        logger.info(f"有效任务平均质量得分: {avg_quality:.2f}/1.0")
        
        logger.info("\n📋 任务详情流水:")
        for task_id in self.tasks_submitted:
            if task_id in self.tasks_audit_results:
                audit = self.tasks_audit_results[task_id]
                status_icon = "✅" if audit.get("audit_status") == "passed" else "⚠️" if audit.get("audit_status") == "warning" else "❌"
                logger.info(f"  {status_icon} {task_id} | 想法: {audit['ideas_count']} | 质量: {audit['ideas_quality_score']:.2f}")
        logger.info("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description="多轮实验循环控制器 (Hermes Loop)")
    parser.add_argument("--workshop-file", type=str, required=True, help="Workshop markdown 文件路径")
    parser.add_argument("--rounds", type=int, default=5, help="最大实验轮数")
    parser.add_argument("--workspace", type=str, default="~/research_platform", help="研究平台根目录")
    parser.add_argument("--ai-scientist", type=str, default="~/ai-scientist-v2", help="AI Scientist 根目录")
    
    args = parser.parse_args()
    
    loop = HermesAuditLoop(
        workspace_root=args.workspace,
        ai_scientist_root=args.ai_scientist
    )
    
    success = loop.run_experiment_loop(
        workshop_file=args.workshop_file,
        max_rounds=args.rounds
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()