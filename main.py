import os
import sys
from bisect import bisect_left, bisect_right
from itertools import accumulate, compress, repeat
from operator import add, and_, ge, itemgetter, le, sub


def _solve_cap_dp(items, W):
    dp = [0]
    rem = sum(x[1] for x in items)
    for _, w, v in items[:-1]:
        rem -= w
        cur = len(dp)
        new_len = cur + w
        if new_len > W + 1:
            new_len = W + 1
        if new_len > cur:
            dp.extend([dp[-1]] * (new_len - cur))
        lo = W - rem if new_len == W + 1 else w
        if lo < w:
            lo = w
        dp[lo:] = map(max, dp[lo:], map(add, dp[lo - w : new_len - w], repeat(v)))
    _, wl, vl = items[-1]
    ans = dp[-1]
    idx2 = W - wl
    if idx2 >= 0:
        cand = (dp[idx2] if idx2 < len(dp) else ans) + vl
        if cand > ans:
            ans = cand
    return ans


def _solve_val_dp(items, W, max_v):
    inf = W + 1
    dp = [0]
    for _, w, v in items:
        cur = len(dp)
        new_len = cur + v
        if new_len > max_v + 1:
            new_len = max_v + 1
        if new_len > cur:
            dp.extend([inf] * (new_len - cur))
        dp[v:] = map(min, dp[v:], map(add, dp[: new_len - v], repeat(w)))
        while len(dp) > 1 and dp[-1] > W:
            dp.pop()
    return len(dp) - 1


def _solve_mitm(items, W):
    # Put heaviest items in L so early lw > W pruning reduces bisect_right calls,
    # and run sorting, prefix-max, bisect_right, and max reduction in pure C.
    by_w = sorted(items, key=lambda x: x[1], reverse=True)
    m = len(by_w)
    mid = m >> 1
    left_it = by_w[: m - mid]
    right_it = by_w[m - mid :]

    sv_r = sum(x[2] for x in right_it)
    shift = sv_r.bit_length()
    mask = (1 << shift) - 1
    cap_lim = ((W + 1) << shift) - 1

    r_arr = [0]
    for _, w, v in right_it:
        r_arr += list(map(add, r_arr, repeat((w << shift) | v)))
    r_arr.sort()
    hi_r = bisect_right(r_arr, cap_lim)
    if hi_r < len(r_arr):
        del r_arr[hi_r:]

    rvs_pad = [-10**18]
    rvs_pad.extend(accumulate(map(and_, r_arr, repeat(mask)), max))

    l_lim = [cap_lim]
    lvs = [0]
    rem_tot = 0
    for _, w, v in left_it:
        ws = w << shift
        rem_tot += w
        if rem_tot > W:
            new_lim = list(map(sub, l_lim, repeat(ws)))
            keep = list(map(ge, new_lim, repeat(0)))
            l_lim.extend(compress(new_lim, keep))
            lvs.extend(compress(map(add, lvs, repeat(v)), keep))
        else:
            l_lim += list(map(sub, l_lim, repeat(ws)))
            lvs += list(map(add, lvs, repeat(v)))

    return max(map(add, lvs, map(rvs_pad.__getitem__, map(bisect_right, repeat(r_arr), l_lim))))


def _exact_ratio_fixup(items):
    # Ensure exact rational non-increasing order v_i / w_i >= v_{i+1} / w_{i+1}
    n = len(items)
    for i in range(1, n):
        ti = items[i]
        wi = ti[1]
        vi = ti[2]
        tj = items[i - 1]
        if vi * tj[1] > tj[2] * wi:
            j = i - 1
            while j > 0:
                tp = items[j - 1]
                if vi * tp[1] > tp[2] * wi:
                    items[j] = tp
                    j -= 1
                else:
                    break
            items[j] = ti


def _bnb_budgeted(items, W, best, budget):
    n = len(items)
    ws = [x[1] for x in items]
    vs = [x[2] for x in items]

    sw = [0] * (n + 1)
    sv = [0] * (n + 1)
    aw = 0
    av = 0
    for i in range(n - 1, -1, -1):
        aw += ws[i]
        av += vs[i]
        sw[i] = aw
        sv[i] = av

    stack = [(0, 0, 0)]
    pop = stack.pop
    push = stack.append
    nodes = 0

    while stack:
        i, cw, cv = pop()
        if i == n:
            if cv > best:
                best = cv
            continue

        rem = W - cw
        if sw[i] <= rem:
            tot = cv + sv[i]
            if tot > best:
                best = tot
            continue

        nodes += 1
        if nodes > budget:
            return best, False

        ub = cv
        r = rem
        k = i
        while k < n:
            wk = ws[k]
            if wk <= r:
                r -= wk
                ub += vs[k]
                k += 1
            else:
                ub += (vs[k] * r) // wk
                break
        if ub <= best:
            continue

        push((i + 1, cw, cv))
        wi = ws[i]
        if wi <= rem:
            nv = cv + vs[i]
            if nv > best:
                best = nv
            push((i + 1, cw + wi, nv))

    return best, True


def _solve_core(core, rem_W, target):
    m = len(core)
    if m == 0 or rem_W <= 0:
        return target if target > 0 else 0
    if m == 1:
        v0 = core[0][2]
        return v0 if v0 > target else target
    if m == 2:
        v = core[0][2]
        if core[1][2] > v:
            v = core[1][2]
        return v if v > target else target

    if rem_W > 1000000:
        _exact_ratio_fixup(core)

    best0 = target if target > 0 else 0
    budget = 250 if m <= 30 else 450
    best, done = _bnb_budgeted(core, rem_W, best0, budget)
    if done:
        return best

    rem_V = sum(x[2] for x in core)
    r = rem_W
    ub = 0
    for _, w, v in core:
        if w <= r:
            r -= w
            ub += v
        else:
            ub += (v * r) // w
            break
    if ub <= best:
        return best
    max_v = ub if ub < rem_V else rem_V

    cost_cap = m * rem_W
    cost_val = m * max_v
    cost_mitm = (1 << (m >> 1)) * 32 if m <= 30 else 10**18

    if cost_mitm <= cost_cap and cost_mitm <= cost_val:
        ans = _solve_mitm(core, rem_W)
    elif cost_cap <= cost_val:
        ans = _solve_cap_dp(core, rem_W)
    else:
        ans = _solve_val_dp(core, rem_W, max_v)
    return ans if ans > best else best


def _solve_small(items, W):
    n = len(items)
    if n == 2:
        v0 = items[0][2]
        v1 = items[1][2]
        return v0 if v0 >= v1 else v1

    items.sort(reverse=True)
    if W > 1000000:
        _exact_ratio_fixup(items)

    cw = 0
    cv = 0
    b = 0
    while b < n:
        _, w, v = items[b]
        if cw + w <= W:
            cw += w
            cv += v
            b += 1
        else:
            break
    if b == n:
        return cv

    ub0 = cv + (items[b][2] * (W - cw)) // items[b][1]
    best = cv
    rw = W - cw
    for _, w, v in items[b + 1 :]:
        if w <= rw:
            rw -= w
            best += v
            if rw == 0:
                break
    if ub0 <= best:
        return best

    stack = [(0, W, 0)]
    pop = stack.pop
    push = stack.append
    nodes = 0
    while stack:
        i, rem, val = pop()
        if i == n:
            if val > best:
                best = val
            continue
        nodes += 1
        if nodes > 250:
            ans = _solve_mitm(items, W)
            return ans if ans > best else best
        r = rem
        ub = val
        k = i
        while k < n:
            _, wk, vk = items[k]
            if wk <= r:
                r -= wk
                ub += vk
                k += 1
            else:
                ub += (vk * r) // wk
                break
        if ub <= best:
            continue
        push((i + 1, rem, val))
        _, wi, vi = items[i]
        if wi <= rem:
            nv = val + vi
            if nv > best:
                best = nv
            push((i + 1, rem - wi, nv))
    return best


def _best_swap(items, b, slack, n):
    """Return max(0, max(vj - vi)) over taken i in [max(0, b-40), b) and
    untaken j in [b, min(n, b+200)) satisfying wj <= slack + wi.

    Computes the same optimum as the O(|i| * |j|) double loop in
    O((|i| + |j|) log |i|) by sorting taken items by weight, precomputing
    suffix-minimum values, and running one bisect_left per untaken item.
    """
    i_start = b - 40 if b > 40 else 0
    j_end = b + 200 if b + 200 < n else n
    i_by_w = sorted(items[i_start:b], key=itemgetter(1))
    m = len(i_by_w)
    if m == 0:
        return 0
    iws = [w for _, w, _ in i_by_w]
    suf = [0] * m
    cur = i_by_w[m - 1][2]
    suf[m - 1] = cur
    for k in range(m - 2, -1, -1):
        v = i_by_w[k][2]
        if v < cur:
            cur = v
        suf[k] = cur
    best_extra = 0
    for _, wj, vj in items[b:j_end]:
        idx = bisect_left(iws, wj - slack)
        if idx < m:
            diff = vj - suf[idx]
            if diff > best_extra:
                best_extra = diff
    return best_extra


def _solve_usable(items, W):
    n = len(items)
    if n <= 12:
        return _solve_small(items, W)

    items.sort(reverse=True)

    cw = 0
    cv = 0
    b = 0
    while b < n:
        _, w, v = items[b]
        if cw + w <= W:
            cw += w
            cv += v
            b += 1
        else:
            break

    L = cv
    rw = W - cw
    for _, w, v in items[b + 1 :]:
        if w <= rw:
            rw -= w
            L += v
            if rw == 0:
                break

    P = items[b][2]
    Q = items[b][1]

    if W <= 1000000:
        slack = W - cw
        margin = P * slack - Q * (L - cv + 1)
        if margin < 0:
            return L

        fixed_w = 0
        fixed_v = 0
        core = []
        core_a = core.append
        for item in items[:b]:
            if Q * item[2] - P * item[1] > margin:
                fixed_w += item[1]
                fixed_v += item[2]
            else:
                core_a(item)
        for item in items[b:]:
            if P * item[1] - Q * item[2] <= margin:
                core_a(item)

        if len(core) > 16 and b > 0 and n <= 600:
            best_extra = _best_swap(items, b, slack, n)
            if cv + best_extra > L:
                L = cv + best_extra
                margin = P * slack - Q * (L - cv + 1)
                if margin < 0:
                    return L
                fixed_w = 0
                fixed_v = 0
                core = []
                core_a = core.append
                for item in items[:b]:
                    if Q * item[2] - P * item[1] > margin:
                        fixed_w += item[1]
                        fixed_v += item[2]
                    else:
                        core_a(item)
                for item in items[b:]:
                    if P * item[1] - Q * item[2] <= margin:
                        core_a(item)
    else:
        rs = [Q * v - P * w for _, w, v in items]
        s_pos = 0
        for r in rs:
            if r > 0:
                s_pos += r
        base_ub_num = P * W + s_pos
        margin = base_ub_num - Q * (L + 1)
        if margin < 0:
            return L

        fixed_w = 0
        fixed_v = 0
        core = []
        core_a = core.append
        neg_margin = -margin
        for item, r in zip(items, rs):
            if r > margin:
                fixed_w += item[1]
                fixed_v += item[2]
            elif r >= neg_margin:
                core_a(item)

        if len(core) > 16 and b > 0 and n <= 600:
            slack = W - cw
            best_extra = _best_swap(items, b, slack, n)
            if cv + best_extra > L:
                L = cv + best_extra
                margin = base_ub_num - Q * (L + 1)
                if margin < 0:
                    return L
                fixed_w = 0
                fixed_v = 0
                core = []
                core_a = core.append
                neg_margin = -margin
                for item, r in zip(items, rs):
                    if r > margin:
                        fixed_w += item[1]
                        fixed_v += item[2]
                    elif r >= neg_margin:
                        core_a(item)

    rem_W = W - fixed_w
    if rem_W < 0:
        return L
    if rem_W == 0 or not core:
        return L if L >= fixed_v else fixed_v

    core = [x for x in core if x[1] <= rem_W]
    if not core:
        return L if L >= fixed_v else fixed_v

    core_w = sum(x[1] for x in core)
    if core_w <= rem_W:
        cand = fixed_v + sum(x[2] for x in core)
        return cand if cand > L else L

    core_ans = _solve_core(core, rem_W, L - fixed_v)
    cand = fixed_v + core_ans
    return cand if cand > L else L


def solve_bytes(raw):
    nums = list(map(int, raw.split()))
    if not nums:
        return b""
    t = nums[0]
    idx = 1
    out = []
    out_a = out.append

    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if n == 0 or W == 0:
            idx += n << 1
            out_a("0")
            continue

        end = idx + (n << 1)

        if n <= 12:
            items = []
            items_a = items.append
            tw = 0
            tv = 0
            for j in range(idx, end, 2):
                w = nums[j]
                if w <= W:
                    v = nums[j + 1]
                    if v:
                        items_a((v / w, w, v))
                        tw += w
                        tv += v
            idx = end
            if not items:
                out_a("0")
            elif tw <= W:
                out_a(str(tv))
            else:
                out_a(str(_solve_small(items, W)))
            continue

        ws = nums[idx:end:2]
        vs = nums[idx + 1 : end : 2]
        idx = end

        if sum(ws) <= W:
            out_a(str(sum(vs)))
            continue

        if W <= 128 and n > (W << 2):
            half = W >> 1
            buckets = [[] for _ in range(half + 1)]
            singles = [0] * (W + 1)
            if max(ws) <= W:
                for w, v in zip(ws, vs):
                    if w > half:
                        if v > singles[w]:
                            singles[w] = v
                    else:
                        buckets[w].append(v)
            else:
                for w, v in zip(ws, vs):
                    if w <= W:
                        if w > half:
                            if v > singles[w]:
                                singles[w] = v
                        else:
                            buckets[w].append(v)
            items = []
            items_a = items.append
            tw = 0
            tv = 0
            for w in range(1, half + 1):
                b = buckets[w]
                if not b:
                    continue
                lim = W // w
                if len(b) > lim:
                    b.sort(reverse=True)
                    b = b[:lim]
                for v in b:
                    items_a((v / w, w, v))
                    tw += w
                    tv += v
            for w in range(half + 1, W + 1):
                v = singles[w]
                if v:
                    items_a((v / w, w, v))
                    tw += w
                    tv += v
            if not items:
                out_a("0")
            elif tw <= W:
                out_a(str(tv))
            else:
                out_a(str(_solve_usable(items, W)))
            continue

        if max(ws) <= W:
            uw = ws
            uv = vs
        else:
            keep = list(map(le, ws, repeat(W)))
            tw = sum(compress(ws, keep))
            if tw <= W:
                out_a(str(sum(compress(vs, keep))))
                continue
            uw = list(compress(ws, keep))
            uv = list(compress(vs, keep))

        if all(uv):
            items = [(v / w, w, v) for w, v in zip(uw, uv)]
        else:
            items = []
            items_a = items.append
            tw = 0
            tv = 0
            for w, v in zip(uw, uv):
                if v:
                    items_a((v / w, w, v))
                    tw += w
                    tv += v
            if not items:
                out_a("0")
                continue
            if tw <= W:
                out_a(str(tv))
                continue

        out_a(str(_solve_usable(items, W)))

    return ("\n".join(out) + "\n").encode()


def main(input_dir="/input", output_dir="/output"):
    try:
        files = os.listdir(input_dir)
    except FileNotFoundError:
        files = None

    if files is not None:
        if len(files) == 1:
            fname = files[0]
        else:
            fname = next(f for f in files if f.endswith(".in"))
        in_path = os.path.join(input_dir, fname)
        stem = fname[:-3] if fname.endswith(".in") else fname
        out_path = os.path.join(output_dir, stem + ".out")
        with open(in_path, "rb") as f:
            raw = f.read()
        res = solve_bytes(raw)
        with open(out_path, "wb") as f:
            f.write(res)
        return

    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as f:
            raw = f.read()
    else:
        raw = sys.stdin.buffer.read()
    sys.stdout.buffer.write(solve_bytes(raw))


if __name__ == "__main__":
    main()
