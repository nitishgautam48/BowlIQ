"""Professional 3D body reconstruction for a delivery.

  estimators.py   Body3DEstimator interface: GVHMR (SMPL-X body from the bowler's track + 2D keypoints) or, without
                  it, the 2D-anchored MotionBERT skeleton ("lifted"); selectable in config/pipeline.yaml → body3d
  body_model.py   SMPL / SMPL-X loader and skinning (the user's licensed model files, see README)
  rig.py          skeleton with per-joint rotations: forward kinematics, quaternion maths
  postprocess.py  constant shape, joint limits, rotation smoothing (One-Euro on quaternions), foot locking during
                  contacts, ground plane + pitch alignment, scale from the bowler's height
  twocam.py       two-camera "Measured 3D": sync refinement, calibration, Pose2Sim triangulation, OpenSim IK
  metrics3d.py    angles and centre of mass from the 3D body, compared with the 2D values
  export.py       per-delivery GLB (animated skinned mesh) + JSON (joints, angles, COM, events)
"""
