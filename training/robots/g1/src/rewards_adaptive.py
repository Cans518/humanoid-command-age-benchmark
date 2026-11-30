"""Local, bounded error-feedback reward bandwidth; no upstream or reference edits."""
import math
import torch


class LegRewardController:
    def __deepcopy__(self, memo):
        # Isaac managers deepcopy term configs. The runner and reward terms must
        # deliberately share this controller, including its checkpointed state.
        memo[id(self)] = self
        return self

    def __init__(self):
        self.spec = {
            'leg_pose': dict(weight=.75, std=.20, bounds=[.10,.30]),
            'knee_pose': dict(weight=.75, std=.28, bounds=[.14,.35]),
            'leg_velocity': dict(weight=.30, std=1.0, bounds=[.50,1.50]),
        }
        self.ema = {k:(v['std']/1.4)**2 for k,v in self.spec.items()}
        self.samples = {}
        self.iteration = 0

    def reward(self, env, command_name, group):
        cmd = env.command_manager.get_term(command_name)
        names = env.scene['robot'].joint_names
        ids = [i for i,n in enumerate(names) if (
            'knee' in n if group == 'knee_pose' else any(x in n for x in ['hip','knee','ankle']))]
        actual = env.scene['robot'].data.joint_vel if group == 'leg_velocity' else env.scene['robot'].data.joint_pos
        reference = cmd.joint_vel if group == 'leg_velocity' else cmd.joint_pos
        error = (actual[:,ids]-reference[:,ids]).square().mean(-1)
        # Keep on device and transfer only once per PPO iteration.
        value = torch.stack((error.detach().mean(),torch.exp(-error.detach()/self.spec[group]['std']**2).mean()))
        total,n = self.samples.get(group,(torch.zeros_like(value),0))
        self.samples[group] = (total+value,n+1)
        return torch.exp(-error/self.spec[group]['std']**2)

    def end_iteration(self):
        assert set(self.samples) == set(self.spec), 'Reward controller disconnected from active manager'
        self.iteration += 1
        out = {'controller_iteration':self.iteration,'groups':{}}
        for key,(total,n) in self.samples.items():
            mse,reward = (total/n).cpu().tolist()
            old = self.spec[key]['std']
            self.ema[key] = .95*self.ema[key]+.05*mse
            lo,hi = self.spec[key]['bounds']
            self.spec[key]['std'] = min(hi,max(lo,1.4*math.sqrt(self.ema[key])))
            out['groups'][key] = dict(mse=mse,rms=math.sqrt(mse),mean_reward=reward,
                                      std_used=old,std_next=self.spec[key]['std'])
        self.samples.clear()
        return out

    def state_dict(self):
        return dict(spec=self.spec,ema=self.ema,iteration=self.iteration)

    def load_state_dict(self,state):
        self.spec=state['spec'];self.ema=state['ema'];self.iteration=state['iteration']
        self.samples.clear()


def install_leg_rewards(cfg):
    from isaaclab.managers import RewardTermCfg
    controller=LegRewardController()
    for group,spec in controller.spec.items():
        setattr(cfg.rewards,'motion_'+group,RewardTermCfg(
            func=controller.reward,weight=spec['weight'],params={'command_name':'motion','group':group}))
    return controller
