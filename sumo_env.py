import os
import sys
import numpy as np

try:
    import libsumo
    USE_LIBSUMO = True
except ImportError:
    USE_LIBSUMO = False
    if "SUMO_HOME" in os.environ:
        tools = os.path.join(os.environ["SUMO_HOME"], "tools")
        sys.path.append(tools)
    import traci

PHASES = [
    "GGGGrrrrrrrr",
    "yyyyrrrrrrrr",
    "rrrrGGGGrrrr",
    "rrrryyyyrrrr",
]
NUM_PHASES = len(PHASES)
YELLOW_PHASES = {1, 3}
GREEN_PHASES = {0, 2}


class SumoEnv:
    def __init__(
        self,
        sumocfg_path: str,
        tls_id: str = "n1",
        max_steps: int = 3600,
        yellow_duration: int = 4,
        green_duration: int = 10,
        use_gui: bool = False,
    ):
        self.sumocfg_path = sumocfg_path
        self.tls_id = tls_id
        self.max_steps = max_steps
        self.yellow_duration = yellow_duration
        self.green_duration = green_duration
        self.use_gui = use_gui

        self._step = 0
        self._current_phase = 0
        self._phase_timer = 0
        self._prev_total_queue = 0.0
        self._waiting_switch = False
        self._running = False

        self._incoming_edges = []
        self._incoming_lanes = []
        self._state_dim = 0

        if USE_LIBSUMO:
            self._traci = libsumo
        else:
            self._traci = traci

    @property
    def action_space_size(self) -> int:
        return len(GREEN_PHASES)

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _build_lane_index(self):
        self._incoming_edges = []
        self._incoming_lanes = []
        controlled = self._traci.trafficlight.getControlledLanes(self.tls_id)
        seen_edges = set()
        for lane in controlled:
            edge = lane.split("_")[0] if "_" in lane else lane.rsplit(".", 1)[0]
            if edge not in seen_edges:
                seen_edges.add(edge)
                self._incoming_edges.append(edge)
            if lane not in self._incoming_lanes:
                self._incoming_lanes.append(lane)
        self._state_dim = len(self._incoming_lanes) * 2 + NUM_PHASES

    def reset(self) -> np.ndarray:
        if self._running:
            self._close_sim()

        sumo_args = [
            "-c", self.sumocfg_path,
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--waiting-time-memory", "1000",
            "--time-to-teleport", "-1",
        ]

        if USE_LIBSUMO:
            libsumo.start(["sumo", "-c", self.sumocfg_path,
                           "--no-step-log", "true",
                           "--no-warnings", "true",
                           "--waiting-time-memory", "1000",
                           "--time-to-teleport", "-1"])
        else:
            binary = "sumo-gui" if self.use_gui else "sumo"
            cmd = [binary] + sumo_args
            traci.start(cmd)

        self._running = True
        self._step = 0
        self._current_phase = 0
        self._phase_timer = 0
        self._waiting_switch = False
        self._prev_total_queue = 0.0

        self._build_lane_index()

        self._traci.trafficlight.setProgram(self.tls_id, "0")
        self._traci.trafficlight.setPhase(self.tls_id, 0)

        for _ in range(5):
            self._traci.simulationStep()
            self._step += 1

        self._prev_total_queue = self._get_total_queue()
        return self._get_state()

    def _get_total_queue(self) -> float:
        total = 0.0
        for lane in self._incoming_lanes:
            total += self._traci.lane.getLastStepHaltingNumber(lane)
        return total

    def _get_state(self) -> np.ndarray:
        queue_lengths = []
        waiting_times = []
        for lane in self._incoming_lanes:
            queue_lengths.append(float(self._traci.lane.getLastStepHaltingNumber(lane)))
            wt = self._traci.lane.getWaitingTime(lane)
            waiting_times.append(min(wt, 300.0) / 300.0)

        phase_onehot = [0.0] * NUM_PHASES
        phase_onehot[self._current_phase] = 1.0

        state = np.array(
            queue_lengths + waiting_times + phase_onehot,
            dtype=np.float32,
        )
        return state

    def step(self, action: int):
        if self._waiting_switch:
            self._phase_timer += 1
            if self._phase_timer >= self.yellow_duration:
                self._waiting_switch = False
                self._current_phase = self._pending_green_phase
                self._traci.trafficlight.setPhase(self.tls_id, self._current_phase)
                self._phase_timer = 0
        else:
            target_green = action * 2
            if target_green != self._current_phase:
                yellow_idx = self._current_phase + 1
                if yellow_idx < NUM_PHASES and yellow_idx in YELLOW_PHASES:
                    self._traci.trafficlight.setPhase(self.tls_id, yellow_idx)
                    self._waiting_switch = True
                    self._pending_green_phase = target_green
                    self._phase_timer = 0
                else:
                    self._current_phase = target_green
                    self._traci.trafficlight.setPhase(self.tls_id, target_green)
                    self._phase_timer = 0
            else:
                self._phase_timer += 1

        self._traci.simulationStep()
        self._step += 1

        cur_queue = self._get_total_queue()
        reward = self._prev_total_queue - cur_queue
        self._prev_total_queue = cur_queue

        done = self._step >= self.max_steps
        next_state = self._get_state()

        info = {
            "total_queue": cur_queue,
            "step": self._step,
            "phase": self._current_phase,
        }
        return next_state, reward, done, info

    def _close_sim(self):
        if not self._running:
            return
        try:
            if USE_LIBSUMO:
                libsumo.close()
            else:
                traci.close()
        except Exception:
            pass
        self._running = False

    def close(self):
        self._close_sim()
