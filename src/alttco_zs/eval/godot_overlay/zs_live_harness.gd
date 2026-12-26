extends Node

# Closed-loop TCP JSON-lines IPC harness for authentic Frame-0 zero-shot eval
# inside real headless Godot. Strictly read-only relative to ALTTCO/.
#
# Protocol (newline-delimited JSON over localhost TCP):
#   Server -> Godot: {"cmd": "step", "mask": <0..7>, "repeat": 2}
#                    {"cmd": "reset"}
#                    {"cmd": "close"}
#   Godot -> Server: {"ok": true, "frame": ..., "x": ..., "y": ..., "vx": ..., "vy": ...,
#                     "facing_dir": ..., "slide_dir": ..., "on_floor": ..., "on_wall": ...,
#                     "is_frozen": ..., "can_release_jump": ..., "in_fireplace": ...,
#                     "freeze_stopped": ..., "freeze_time_left": ..., "coyote_timer": ...,
#                     "jump_buffer_timer": ..., "completed": ...,
#                     "active_tiles": [[cx, cy, type_id, norm_val], ...]}

const LEVEL_SCENE_PATH := "res://scenes/level.tscn"

var _port: int = 0
var _peer: StreamPeerTCP = null
var _level: Node
var _player: CharacterBody2D
var _game_end: Area2D
var _freeze_timer: Timer
var _special_tiles: Array = []

var _frame_idx: int = 0
var _pending_repeat: int = 0
var _active_mask: int = 0
var _need_reply: bool = false
var _rx_buf: String = ""
var _ready_done: bool = false


func _ready() -> void:
	process_priority = 1000
	get_tree().set_meta("zs_disable_scene_change", true)
	Engine.physics_ticks_per_second = 60
	_parse_args()
	_silence_node(get_node_or_null("/root/Music"))
	_load_level()
	_connect()
	_send_json(_build_state())
	_ready_done = true


func _parse_args() -> void:
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		if args[i] == "--port" and i + 1 < args.size():
			_port = int(args[i + 1])
			i += 2
		else:
			i += 1


func _silence_node(n: Node) -> void:
	if n != null and n is AudioStreamPlayer:
		(n as AudioStreamPlayer).stop()
		(n as AudioStreamPlayer).autoplay = false
		(n as AudioStreamPlayer).volume_db = -80.0


func _silence_recursive(node: Node) -> void:
	_silence_node(node)
	for c in node.get_children():
		_silence_recursive(c)


func _load_level() -> void:
	_level = load(LEVEL_SCENE_PATH).instantiate()
	add_child(_level)
	var st_layer: TileMapLayer = _level.get_node("SpecialTiles")
	st_layer.update_internals()
	_silence_recursive(_level)

	_player = _level.get_node("Player")
	_player.zs_use_virtual_input = true
	_player.zs_mask = 0
	_player.zs_prev_mask = 0
	_freeze_timer = _player.get_node("FreezeTimer")
	_game_end = _level.get_node("GameEnd")

	_special_tiles.clear()
	for child in st_layer.get_children():
		var tid := _detect_tile_type(child)
		if tid == 2 or tid == 5 or tid == 6:
			var pos: Vector2 = child.position
			var cx := int(floor(pos.x / 8.0))
			var cy := int(floor(pos.y / 8.0))
			var anim: AnimationPlayer = child.get_node_or_null("AnimationPlayer")
			_special_tiles.append({"cx": cx, "cy": cy, "tid": tid, "anim": anim})

	_frame_idx = 0


func _detect_tile_type(node: Node) -> int:
	var n := node.name.to_lower()
	if n.begins_with("water"):
		return 2
	if n.begins_with("fireplace"):
		return 3
	if n.begins_with("freezer"):
		return 4
	if n.begins_with("cloud"):
		return 5
	if n.begins_with("spring"):
		return 6
	var s = node.get_script()
	if s != null:
		var sp := str(s.resource_path).to_lower()
		if "water_block" in sp:
			return 2
		if "fireplace" in sp:
			return 3
		if "freezer_block" in sp:
			return 4
		if "cloud_block" in sp:
			return 5
		if "spring" in sp:
			return 6
	return 0


func _connect() -> void:
	if _port <= 0:
		push_error("zs_live_harness requires --port")
		get_tree().quit(2)
		return
	_peer = StreamPeerTCP.new()
	var err := _peer.connect_to_host("127.0.0.1", _port)
	if err != OK:
		push_error("Failed to connect to port %d: %d" % [_port, err])
		get_tree().quit(3)
		return
	var tries := 0
	while tries < 500:
		_peer.poll()
		if _peer.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			_peer.set_no_delay(true)
			return
		OS.delay_msec(10)
		tries += 1
	push_error("Timeout connecting to port %d" % _port)
	get_tree().quit(4)


func _send_json(d: Dictionary) -> void:
	var txt := JSON.stringify(d) + "\n"
	_peer.put_data(txt.to_utf8_buffer())


func _read_line_blocking() -> String:
	while true:
		_peer.poll()
		if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			return ""
		var nl := _rx_buf.find("\n")
		if nl >= 0:
			var line := _rx_buf.substr(0, nl)
			_rx_buf = _rx_buf.substr(nl + 1)
			return line
		var avail := _peer.get_available_bytes()
		if avail > 0:
			var res := _peer.get_data(avail)
			if res[0] == OK:
				_rx_buf += (res[1] as PackedByteArray).get_string_from_utf8()
		else:
			OS.delay_usec(200)
	return ""


func _build_state() -> Dictionary:
	var active := []
	for item in _special_tiles:
		var anim: AnimationPlayer = item["anim"]
		if anim != null and anim.is_playing():
			var tid: int = item["tid"]
			var tpos: float = anim.current_animation_position
			var tlen: float = anim.current_animation_length
			if tid == 2:
				# Water frozen timer remaining [0..1]
				var rem := clampf((4.0 - tpos) / 4.0, 0.0, 1.0)
				if rem > 0.0:
					active.append([item["cx"], item["cy"], tid, rem])
			elif tid == 5:
				# Cloud state: passable for first 1.5s of 2.0s anim
				var c_val := 1.0
				if tpos < 1.5:
					c_val = clampf(tpos / 1.5, 0.0, 1.0)
				active.append([item["cx"], item["cy"], tid, c_val])
			elif tid == 6:
				# Spring readiness: 0..1 during 1.0s cooldown
				var sp_val := clampf(tpos / maxf(tlen, 1.0), 0.0, 1.0)
				active.append([item["cx"], item["cy"], tid, sp_val])

	return {
		"ok": true,
		"frame": _frame_idx,
		"x": _player.position.x,
		"y": _player.position.y,
		"vx": _player.velocity.x,
		"vy": _player.velocity.y,
		"facing_dir": float(_player.facing_dir),
		"slide_dir": float(_player.slide_dir),
		"on_floor": _player.is_on_floor(),
		"on_wall": _player.is_on_wall(),
		"is_frozen": bool(_player.is_frozen),
		"can_release_jump": bool(_player.can_release_jump),
		"in_fireplace": bool(_player.zs_in_fireplace),
		"freeze_stopped": _freeze_timer.is_stopped(),
		"freeze_time_left": float(_freeze_timer.time_left),
		"coyote_timer": float(_player.coyote_timer),
		"jump_buffer_timer": float(_player.jump_buffer_timer),
		"completed": bool(_game_end.zs_completed),
		"active_tiles": active,
	}


func _physics_process(_delta: float) -> void:
	if not _ready_done:
		return

	if _need_reply:
		_frame_idx += 1
		_pending_repeat -= 1
		if _pending_repeat <= 0:
			_need_reply = false
			_send_json(_build_state())
		else:
			_player.zs_prev_mask = _player.zs_mask
			_player.zs_mask = _active_mask
			return

	# Wait for next command from Python controller
	while true:
		var line := _read_line_blocking()
		if line == "":
			get_tree().quit(0)
			return
		var msg = JSON.parse_string(line)
		if typeof(msg) != TYPE_DICTIONARY:
			continue
		var cmd: String = str(msg.get("cmd", ""))
		if cmd == "close":
			get_tree().quit(0)
			return
		elif cmd == "step":
			_active_mask = int(msg.get("mask", 0))
			_pending_repeat = max(1, int(msg.get("repeat", 2)))
			_player.zs_prev_mask = _player.zs_mask
			_player.zs_mask = _active_mask
			_need_reply = true
			return
		elif cmd == "reset":
			remove_child(_level)
			_level.free()
			_load_level()
			_send_json(_build_state())
			return
