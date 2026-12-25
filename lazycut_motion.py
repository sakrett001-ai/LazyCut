"""Contact and rig checks on the pinned scene's post-IK world transforms."""
import json
from math import hypot


# Production tolerances for this rig, not clinical limits. The JS plate probe
# counts vertices at least 2 mm inside the structural panel.
ANGLES = dict(elbow=140, wrist=52, knee=125, ankle=40)
LIMITS = dict(floor_mm=4, step_mm=4, drift_mm=8, axis_mm=8, gap_mm=4,
              finger_mm=3, min_digits=3, plate_mm=2, min_vertices=3, angles_deg=ANGLES)


def distance(a, b):
    return hypot(a[0] - b[0], a[2] - b[2])


def analyze(poses, fps=30, expected_ticks=None):
    """Group contiguous faults by rig, side (or plate owner), and rule.

    Frames are zero based, intervals inclusive. Video time and simulation
    time differ at impacts. Assess support across all render partitions.
    """
    if not poses or fps <= 0:
        raise ValueError('No poses or invalid frame rate')
    ticks = [p['tick'] for p in poses]
    if (any(p['frame'] != i for i, p in enumerate(poses)) or
            any(a >= b for a, b in zip(ticks, ticks[1:])) or
            (expected_ticks is not None and ticks != list(expected_ticks))):
        raise ValueError('Incomplete or reordered pose sequence')
    json.dumps(poses, allow_nan=False)
    events, releases, latest, contacts = [], [], {}, {}
    stats = dict(supports=0, comparisons=0, max_step_mm=0., max_drift_mm=0.,
                 hammer_checks=0, guard_checks=0, shield_checks=0)
    shield_frames = set()

    def flag(code, side, value, unit, xy, zone=None):
        key = actor, code, side
        event = latest.get(key)
        if not event or event['last'] != n-1:
            event = dict(level='warning' if code in ANGLES else 'error',
                         code=code, actor=actor, side=side, first=n, zones=[])
            latest[key] = event
            events.append(event)
        if zone and zone not in event['zones']:
            event['zones'].append(zone)
        if 'value' not in event or value > event['value']:
            event.update(peak=n, value=value, unit=unit, xy=xy)
        event.update(last=n)

    for n, pose in enumerate(poses):
        for actor in ('w', 'b'):
            body = pose[actor]
            if len(body['feet']) != 2 or set(body['plates']) != {'w', 'b'}:
                raise ValueError('Missing feet or shields')
            for i, side in enumerate(('left', 'right')):
                foot = body['feet'][i]
                planted = foot['plant'] and foot['load'] > 0
                if planted:
                    stats['supports'] += 1
                low = min(('heel', 'toe'), key=lambda k: foot[k][1])
                y = foot[low][1]
                if y < -LIMITS['floor_mm'] or (planted and y > LIMITS['floor_mm']):
                    flag('contact', side, abs(y), 'mm', foot[low+'XY'])
                slips = []
                for pad in ('heel', 'toe'):
                    key = actor, side, pad
                    point = foot[pad]
                    bevel = pad == 'toe' and foot['tip']
                    previous = contacts.pop(key, None)
                    if not planted or abs(point[1]) > LIMITS['floor_mm']:
                        continue
                    origin = point
                    if previous and previous[2] == bevel:
                        origin, last, _ = previous
                        step, drift = distance(point, last), distance(point, origin)
                        stats['comparisons'] += 1
                        stats['max_step_mm'] = max(stats['max_step_mm'], step)
                        stats['max_drift_mm'] = max(stats['max_drift_mm'], drift)
                        if step > LIMITS['step_mm'] or drift > LIMITS['drift_mm']:
                            slips.append((max(step, drift), foot[pad+'XY']))
                    contacts[key] = origin, point, bevel
                if slips:
                    mm, xy = max(slips, key=lambda pair: pair[0])
                    flag('slip', side, mm, 'mm', xy)

                hand = body['grip'] if i else body['grip']['guard']
                if len(hand['digits']) != 5:
                    raise ValueError('Incomplete digit sample')
                bad = hand['expected'] != hand['attached']
                if hand['expected']:
                    stats['hammer_checks' if i else 'guard_checks'] += 1
                    near = [d <= LIMITS['finger_mm'] for d in hand['digits']]
                    bad |= (hand['axis'] > LIMITS['axis_mm'] or hand['gap'] > LIMITS['gap_mm']
                            or not near[0] or sum(near) < LIMITS['min_digits'])
                elif i and not bad and n and poses[n-1][actor]['grip']['expected']:
                    releases.append(dict(frame=n, actor=actor, side=side))
                if bad:
                    flag('grip', side, hand['axis'], 'mm', hand['xy'])

                joint = body['skeleton']
                markers = dict(knee=joint[side+'Shin'], wrist=hand['xy'],
                               elbow=joint[side+'Fore'], ankle=joint[side+'Foot'])
                for code, limit in ANGLES.items():
                    angle = abs(body['angles'][side][code])
                    if angle > limit:
                        flag(code, side, angle, 'deg', markers[code])

            for owner, plate in body['plates'].items():
                stats['shield_checks'] += 1
                if not 0 <= plate['deep'] <= plate['inside'] <= plate['tested'] or not plate['tested']:
                    raise ValueError('Invalid plate sample')
                if plate['deep'] >= LIMITS['min_vertices']:
                    shield_frames.add(n)
                    flag('shield', owner, plate['deep'], 'vertices', plate['xy'], plate['zone'])

    def count(code):
        return sum(e['code'] == code for e in events)
    for event in events:
        event['value'] = round(event['value'], 4)
    for key in ('max_step_mm', 'max_drift_mm'):
        stats[key] = round(stats[key], 5)
    warnings = sum(e['level'] == 'warning' for e in events)
    stats.update(slips=count('slip'), grip_errors=count('grip'), shield_frames=len(shield_frames),
                 shield_events=count('shield'), contact_errors=count('contact'),
                 angle_events=warnings, errors=len(events)-warnings, warnings=warnings)
    return dict(version=1, fps=fps, ok=not stats['errors'], limits=LIMITS, summary=stats,
                events=events, releases=releases, poses=poses)
