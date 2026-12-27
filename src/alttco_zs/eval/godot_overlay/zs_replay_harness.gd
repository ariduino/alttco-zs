extends Node

# Single-player headless replay harness for alttco-zs physics parity tests.
# Uses global Input.action_press / release on exact transitions.

const LEVEL_SCENE_PATH := "res://scenes/level.tscn"

var _replay_path: String = ""
var _trace_out: String = ""
var _max_frames: int = 0
var _has_start_pos: bool = false
var _start_x: float = 0.0
var _start_y: float = 0.0
var _actions: PackedByteArray = PackedByteArray()
var _prev_mask: int = 0
var _frame_idx: int = 0
var _completed: bool = false

var _level: Node
var _player: CharacterBody2D
var _game_end: Area2D
var _trace_rows: PackedStringArray = PackedStringArray()


class _PostTickSampler extends Node:
	var owner_harness: Node
	func _process(_delta: float) -> void:
		owner_harness._sample_after_tick()


func _ready() -> void:
	get_tree().set_meta("zs_disable_scene_change", true)
	Engine.physics_ticks_per_second = 60
	_parse_args()
	_silence_node(get_node_or_null("/root/Music"))

	_load_actions()

	_level = load(LEVEL_SCENE_PATH).instantiate()
	add_child(_level)
	var special_tiles: TileMapLayer = _level.get_node("SpecialTiles")
	special_tiles.update_internals()

	_player = _level.get_node("Player")
	_player.zs_use_virtual_input = false
	if _has_start_pos:
		_player.global_position = Vector2(_start_x, _start_y)
	_game_end = _level.get_node("GameEnd")
	_silence_recursive(_level)

	Input.action_release("left")
	Input.action_release("right")
	Input.action_release("jump")
	Input.action_release("pause")
	_prev_mask = 0

	_apply_frame_input()

	var sampler := _PostTickSampler.new()
	sampler.process_priority = 1000
	sampler.owner_harness = self
	add_child(sampler)


func _silence_node(n: Node) -> void:
	if n != null and n is AudioStreamPlayer:
		(n as AudioStreamPlayer).stop()
		(n as AudioStreamPlayer).autoplay = false
		(n as AudioStreamPlayer).volume_db = -80.0


func _silence_recursive(node: Node) -> void:
	_silence_node(node)
	for c in node.get_children():
		_silence_recursive(c)


func _parse_args() -> void:
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		if args[i] == "--replay" and i + 1 < args.size():
			_replay_path = args[i + 1]
			i += 2
		elif args[i] == "--trace-out" and i + 1 < args.size():
			_trace_out = args[i + 1]
			i += 2
		elif args[i] == "--max-frames" and i + 1 < args.size():
			_max_frames = int(args[i + 1])
			i += 2
		elif args[i] == "--start-x" and i + 1 < args.size():
			_start_x = float(args[i + 1])
			_has_start_pos = true
			i += 2
		elif args[i] == "--start-y" and i + 1 < args.size():
			_start_y = float(args[i + 1])
			_has_start_pos = true
			i += 2
		else:
			i += 1


func _load_actions() -> void:
	if _replay_path == "":
		return
	var f := FileAccess.open(_replay_path, FileAccess.READ)
	if f == null:
		return
	var data = JSON.parse_string(f.get_as_text())
	f.close()
	if typeof(data) == TYPE_DICTIONARY and data.has("actions"):
		for v in data["actions"]:
			_actions.append(int(v))


func _apply_frame_input() -> void:
	var mask := 0
	if _frame_idx < _actions.size():
		mask = int(_actions[_frame_idx])
	var diff := mask ^ _prev_mask
	if (diff & 1) != 0:
		if (mask & 1) != 0:
			Input.action_press("left")
		else:
			Input.action_release("left")
	if (diff & 2) != 0:
		if (mask & 2) != 0:
			Input.action_press("right")
		else:
			Input.action_release("right")
	if (diff & 4) != 0:
		if (mask & 4) != 0:
			Input.action_press("jump")
		else:
			Input.action_release("jump")
	_prev_mask = mask


func _sample_after_tick() -> void:
	var ft: Timer = _player.get_node("FreezeTimer")
	var done_now: bool = bool(_game_end.zs_completed)
	if done_now:
		_completed = true
	var row := "%d,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%.4f,%d,%d" % [
		_frame_idx,
		_player.position.x,
		_player.position.y,
		_player.velocity.x,
		_player.velocity.y,
		1 if _player.is_frozen else 0,
		1 if _player.is_on_floor() else 0,
		1 if _player.is_on_wall() else 0,
		1 if ft.is_stopped() else 0,
		ft.time_left,
		1 if _completed else 0,
		_prev_mask,
	]
	_trace_rows.append(row)
	_frame_idx += 1

	var limit := _max_frames if _max_frames > 0 else _actions.size()
	if _completed or (limit > 0 and _frame_idx >= limit):
		_flush_and_quit()
		return
	_apply_frame_input()


func _flush_and_quit() -> void:
	if _trace_out != "":
		var wf := FileAccess.open(_trace_out, FileAccess.WRITE)
		if wf != null:
			wf.store_string("\n".join(_trace_rows) + "\n")
			wf.close()
	get_tree().quit(0)
