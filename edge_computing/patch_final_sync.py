import ast
import pathlib
import shutil

candidates = [
    pathlib.Path("anpr_live_pro_2.py"),
    pathlib.Path("edge_computing/anpr_live_pro_2.py"),
    pathlib.Path.home() / "EdgeAI_Project" / "edge_computing" / "anpr_live_pro_2.py",
]
target = next((p for p in candidates if p.exists()), None)
assert target is not None, "anpr_live_pro_2.py not found!"

src = target.read_text(encoding="utf-8-sig")
if "def claim_for_backend_sync(" in src:
    print("Already patched ->", target.resolve())
    raise SystemExit(0)

backup = target.with_suffix(".py.bak")
if not backup.exists():
    shutil.copy2(target, backup)
    print("Backup saved ->", backup.resolve())

replacements = [
    (
        "        min_votes: int = 3,\n        dedup_window_sec: float = 30.0,",
        "        min_votes: int = 3,\n        max_votes: int = 9,\n        dedup_window_sec: float = 30.0,",
    ),
    (
        "        self.min_votes = min_votes\n        self.dedup_window_sec = dedup_window_sec",
        "        self.min_votes = min_votes\n        self.max_votes = max_votes\n        self.dedup_window_sec = dedup_window_sec",
    ),
    (
        "        self.recent_plate_ts: Dict[str, Tuple[float, int]] = {}",
        "        self.recent_plate_ts: Dict[str, Tuple[float, int]] = {}\n"
        "        self.track_backend_pushed: set = set()\n"
        "        self.backend_pushed_plate_ts: Dict[str, float] = {}",
    ),
    (
        '            # Already locked? Upgrade consensus & refresh dedup cache so upgraded plates never duplicate\n'
        '            if tid in self.track_event_map:\n'
        '                ev = self.track_event_map[tid]\n'
        '                self.recent_plate_ts[clean_alnum(best_plate)] = (event_epoch, tid)\n'
        '                if (\n'
        '                    ev["plate_number"] != best_plate\n'
        '                    or vote_cnt > ev["votes"]\n'
        '                    or final_conf > ev["ocr_conf"] + 0.01\n'
        '                    or is_finalize\n'
        '                ):\n'
        '                    province = ev["province"]\n'
        '                    if not province and is_finalize:',
        '            # Already locked? Upgrade consensus & refresh dedup cache so upgraded plates never duplicate\n'
        '            if tid in self.track_event_map:\n'
        '                ev = self.track_event_map[tid]\n'
        '                is_voting_done = is_finalize or (total_reads >= self.max_votes)\n'
        '                self.recent_plate_ts[clean_alnum(best_plate)] = (event_epoch, tid)\n'
        '                if (\n'
        '                    ev["plate_number"] != best_plate\n'
        '                    or vote_cnt > ev["votes"]\n'
        '                    or final_conf > ev["ocr_conf"] + 0.01\n'
        '                    or is_voting_done\n'
        '                ):\n'
        '                    province = ev["province"]\n'
        '                    if not province and is_voting_done:',
    ),
    (
        '                    if is_finalize:\n                        self._sync_csv()\n                return None',
        '                    if is_voting_done:\n                        self._sync_csv()\n                return None',
    ),
    (
        '    def get_live_labels(self) -> Dict[int, dict]:',
        '    def claim_for_backend_sync(self, tid: int, event_epoch: float, is_finalize: bool = False) -> Optional[dict]:\n'
        '        """Return the finalized, highest-accuracy event ONCE per track after voting finishes."""\n'
        '        with self.lock:\n'
        '            if tid in self.track_backend_pushed:\n'
        '                return None\n'
        '            ev = self.track_event_map.get(tid)\n'
        '            if ev is None:\n'
        '                return None\n'
        '            total_reads = self.track_total_reads.get(tid, ev.get("total_reads", 0))\n'
        '            if not is_finalize and total_reads < self.max_votes:\n'
        '                return None\n'
        '            self.track_backend_pushed.add(tid)\n'
        '            clean_key = clean_alnum(ev["plate_number"])\n'
        '            prev_ts = self.backend_pushed_plate_ts.get(clean_key)\n'
        '            if prev_ts is not None and abs(event_epoch - prev_ts) < self.dedup_window_sec:\n'
        '                return None\n'
        '            self.backend_pushed_plate_ts[clean_key] = event_epoch\n'
        '            return ev\n\n'
        '    def get_live_labels(self) -> Dict[int, dict]:',
    ),
    (
        '        min_votes=args.min_votes,\n        dedup_window_sec=args.dedup_window,',
        '        min_votes=args.min_votes,\n        max_votes=args.max_votes,\n        dedup_window_sec=args.dedup_window,',
    ),
    (
        '                    if ev is not None:\n'
        '                        print(\n'
        '                            f"[LOCKED] #{ev[\'event_id\']:02d} [{ev[\'direction\']:<5s}] {ev[\'full_plate\']:<12s} | "\n'
        '                            f"conf={ev[\'ocr_conf\']*100:4.1f}% | votes={ev[\'votes\']}/{ev[\'total_reads\']} | "\n'
        '                            f"{ev[\'vehicle_type\']} | ocr={lat_ms:.0f}ms"\n'
        '                        )\n'
        '                        backend_client.enqueue_event(ev)',
        '                    if ev is not None:\n'
        '                        print(\n'
        '                            f"[LOCKED] #{ev[\'event_id\']:02d} [{ev[\'direction\']:<5s}] {ev[\'full_plate\']:<12s} | "\n'
        '                            f"conf={ev[\'ocr_conf\']*100:4.1f}% | votes={ev[\'votes\']}/{ev[\'total_reads\']} | "\n'
        '                            f"{ev[\'vehicle_type\']} | ocr={lat_ms:.0f}ms"\n'
        '                        )\n'
        '                        if args.sync_mode == "instant":\n'
        '                            backend_client.enqueue_event(ev)\n'
        '                    if args.sync_mode == "final":\n'
        '                        ready_ev = state_manager.claim_for_backend_sync(job.track_id, job.event_epoch, is_finalize=False)\n'
        '                        if ready_ev is not None:\n'
        '                            print(\n'
        '                                f"[SYNC  ] #{ready_ev[\'event_id\']:02d} [{ready_ev[\'direction\']:<5s}] {ready_ev[\'full_plate\']:<12s} | "\n'
        '                                f"conf={ready_ev[\'ocr_conf\']*100:4.1f}% | votes={ready_ev[\'votes\']}/{ready_ev[\'total_reads\']} -> FastAPI"\n'
        '                            )\n'
        '                            backend_client.enqueue_event(ready_ev)',
    ),
    (
        '                    if ev is not None:\n'
        '                        print(\n'
        '                            f"[LOCKED] #{ev[\'event_id\']:02d} [{ev[\'direction\']:<5s}] {ev[\'full_plate\']:<12s} | "\n'
        '                            f"conf={ev[\'ocr_conf\']*100:4.1f}% | votes={ev[\'votes\']}/{ev[\'total_reads\']} | {ev[\'vehicle_type\']}"\n'
        '                        )\n'
        '                        backend_client.enqueue_event(ev)',
        '                    if ev is not None:\n'
        '                        print(\n'
        '                            f"[LOCKED] #{ev[\'event_id\']:02d} [{ev[\'direction\']:<5s}] {ev[\'full_plate\']:<12s} | "\n'
        '                            f"conf={ev[\'ocr_conf\']*100:4.1f}% | votes={ev[\'votes\']}/{ev[\'total_reads\']} | {ev[\'vehicle_type\']}"\n'
        '                        )\n'
        '                        if args.sync_mode == "instant":\n'
        '                            backend_client.enqueue_event(ev)\n'
        '                    if args.sync_mode == "final":\n'
        '                        ready_ev = state_manager.claim_for_backend_sync(job.track_id, job.event_epoch, is_finalize=True)\n'
        '                        if ready_ev is not None:\n'
        '                            print(\n'
        '                                f"[SYNC  ] #{ready_ev[\'event_id\']:02d} [{ready_ev[\'direction\']:<5s}] {ready_ev[\'full_plate\']:<12s} | "\n'
        '                                f"conf={ready_ev[\'ocr_conf\']*100:4.1f}% | votes={ready_ev[\'votes\']}/{ready_ev[\'total_reads\']} -> FastAPI"\n'
        '                            )\n'
        '                            backend_client.enqueue_event(ready_ev)',
    ),
    (
        '    parser.add_argument("--no-backend", action="store_true", help="Disable pushing locked events to FastAPI backend")',
        '    parser.add_argument("--no-backend", action="store_true", help="Disable pushing locked events to FastAPI backend")\n'
        '    parser.add_argument("--sync-mode", choices=["final", "instant"], default="final", help="Sync to FastAPI after voting finishes (final) or on first lock (instant)")',
    ),
]

normalized = src.replace("\r\n", "\n")
for idx, (old, new) in enumerate(replacements, 1):
    assert old in normalized, f"Pattern #{idx} not found in {target}!"
    normalized = normalized.replace(old, new, 1)

ast.parse(normalized)
target.write_text(normalized, encoding="utf-8")
print("PATCHED & SYNTAX VERIFIED OK ->", target.resolve())