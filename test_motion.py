"""Deterministic contact fixtures. No browser, GPU or game files needed."""
import copy
import json
import unittest
from unittest.mock import patch
from io import StringIO

import lazycut
from lazycut_motion import analyze


def samples(count=3):
    xy = [.2, .4]

    def foot():
        return dict(heel=[0, 0, 0], toe=[0, 0, 300], heelXY=xy, toeXY=xy,
                    plant=True, load=.5, tip=False)

    def hand():
        return dict(expected=True, attached=True, axis=0, gap=0, digits=[.1]*5, xy=xy)

    def plate():
        return dict(deep=0, inside=0, tested=500, xy=None, zone=None)

    def body():
        return dict(feet=[foot(), foot()], grip=dict(hand(), guard=hand()),
                    plates=dict(w=plate(), b=plate()),
                    skeleton={s+j: xy for s in ('left','right') for j in ('Shin','Fore','Foot')},
                    angles={s: dict(knee=25, wrist=8, ankle=-4, elbow=60)
                            for s in ('left','right')})

    return [dict(frame=n, tick=n*3, w=body(), b=body()) for n in range(count)]


class Checks(unittest.TestCase):
    def test_clean_and_sequence(self):
        data = samples()
        self.assertEqual(analyze(data)['summary']['comparisons'], 16)
        self.assertTrue(analyze(data)['ok'])
        with self.assertRaises(ValueError):
            analyze(data[::2])
        with self.assertRaises(ValueError):
            analyze(data, 30, [0, 1, 2])
        data[1]['b']['grip']['axis'] = float('nan')
        with self.assertRaises(ValueError):
            analyze(data)

    def test_drift_and_single_impact(self):
        data = samples(6)
        for n, p in enumerate(data):
            for k in ['heel', 'toe']:
                p['w']['feet'][1][k][0] = 3*n
        data[5]['b']['feet'][0]['heel'][2] = -5
        r = analyze(data)
        self.assertEqual(r['summary']['slips'], 2)
        slow, fast = r['events']
        self.assertEqual((slow['first'], slow['peak'], slow['value']), (3, 5, 15))
        self.assertEqual((fast['actor'], fast['side'], fast['value']), ('b', 'left', 5))

    def test_swing_roll_and_missing_contact(self):
        data = samples(4)
        f = [p['b']['feet'][0] for p in data]
        f[1].update(tip=True, heel=[0,20,20], toe=[0,0,309])
        f[2].update(plant=False, load=0, heel=[40,60,0], toe=[55,45,300])
        f[3].update(heel=[100,0,0], toe=[100,0,300])
        self.assertTrue(analyze(data)['ok'])
        f[2].update(plant=True, load=1)
        self.assertEqual(analyze(data)['summary']['contact_errors'], 1)
        f[2].update(plant=False, load=0, heel=[0,-8,0])
        self.assertEqual(analyze(data)['events'][0]['code'], 'contact')

    def test_expected_release_and_hand_contacts(self):
        data = samples()
        data[0]['b']['grip'].update(digits=[1,1,1,6,7], slip=180)
        for p in data[1:]:
            p['b']['grip'].update(expected=False, attached=False, axis=150, digits=[180]*5)
        r = analyze(data)
        self.assertEqual(r['releases'], [dict(frame=1, actor='b', side='right')])
        self.assertEqual(r['summary']['hammer_checks'], 4)
        self.assertTrue(r['ok'])
        for change in (dict(attached=False), dict(axis=9), dict(gap=5),
                       dict(digits=[7,1,1,1,1]), dict(digits=[1,1,4,4,4])):
            broken = copy.deepcopy(data)
            broken[1]['w']['grip']['guard'].update(change)
            self.assertEqual(analyze(broken)['events'][0]['side'], 'left')
        data[1]['b']['grip']['attached'] = True
        self.assertEqual(analyze(data)['summary']['grip_errors'], 1)

    def test_shield_owner_and_grouping(self):
        data = samples(5)
        for p, v in zip(data, [4, 50, 3, 2, 6]):
            p['b']['plates']['w'].update(deep=v, inside=56, zone='leg', xy=[.1,.2])
        data[1]['b']['plates']['w']['zone'] = 'torso'
        data[2]['b']['plates']['b'].update(deep=10, inside=20, zone='head', xy=[.2,.3])
        r = analyze(data)
        self.assertEqual((r['summary']['shield_frames'], r['summary']['shield_events']), (4, 3))
        a, b, c = r['events']
        self.assertEqual((a['first'], a['last'], a['peak'], c['first']), (0, 2, 1, 4))
        self.assertEqual(a['zones'], ['leg', 'torso'])
        self.assertEqual((b['actor'], b['side']), ('b','b'))
        self.assertFalse(r['ok'])

    def test_advisory_angles(self):
        data = samples()
        data[0]['w']['angles']['left'].update(knee=130, elbow=141, ankle=-41, wrist=53)
        r = analyze(data)
        self.assertTrue(r['ok'])
        self.assertEqual(r['summary']['angle_events'], 4)

    def test_cli_strict_scan_preserves_json(self):
        poses = samples(277)
        poses[3]['b']['grip']['axis'] = 100
        args = ['lazycut', 'motion', 'input.json', '--runtime', '.', '--strict-motion']
        with patch.object(lazycut, 'scene_settings', return_value=dict(frames=277, fps=30)), \
             patch('lazycut_rooks.scan', return_value=(poses, dict(renderer='fixture'))), \
             patch('sys.argv', args), patch('sys.stdout', new_callable=StringIO) as out:
            with self.assertRaises(SystemExit) as e:
                lazycut.main()
            self.assertEqual(e.exception.code, 1)
            self.assertEqual(json.loads(out.getvalue())['motion']['summary']['grip_errors'], 1)
