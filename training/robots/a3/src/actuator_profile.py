"""Explicit A3 ankle damping sensitivity. K, action scale, contacts and USD unchanged."""
def apply(cfg,damping):
    assert 1.2<=damping<=4.0
    feet=cfg.scene.robot.actuators['feet'];assert set(feet.stiffness.values())=={60.}
    feet.damping={k:float(damping)for k in feet.damping}

def audit(robot,damping):
    import torch
    a=robot.actuators['feet'];assert torch.allclose(a.damping,torch.full_like(a.damping,damping))
    assert torch.allclose(a.stiffness,torch.full_like(a.stiffness,60.))
    return {'name':'A3_ankle_damping_'+str(damping),'ankle_damping_Nms_per_rad':damping,'ankle_stiffness_Nm_per_rad':60.,'actual_native_initialized_damping_range':[float(a.damping.min()),float(a.damping.max())],'action_scale_unchanged':True,'asset_collision_solver_contacts_unchanged':True,'policy_only_comparison':False,'model_must_be_deployed_with_this_actuator_profile':True}
