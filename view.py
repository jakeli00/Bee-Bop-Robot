"""Open the bare model with servo sliders: python view.py (mjpython on macOS)."""
import os
import mujoco
import mujoco.viewer

D = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(D, "beebop.xml"))
mujoco.viewer.launch(m, mujoco.MjData(m))
