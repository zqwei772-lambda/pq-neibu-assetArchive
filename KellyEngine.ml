(* 模块定义：离散马尔可夫决策过程中的凯利准则应用 *)
module KellyEngine = struct

  (* 策略类型：定义资本分配因子 (Capital Allocation Factor) *)
  type strat_t = 
    | K_Opt      (* 凯利最优对数增长 *)
    | F_Const of float (* 固定比例 f *)
    | Omega      (* 全额博弈 (Full exposure) *)

  (* 风险参数：定义伯努利试验的收益率分布 *)
  type risk_params = {
    p_win : float;    (* 获胜概率 *)
    alpha : float;    (* 获胜时的净收益率 (Upside ratio) *)
    beta  : float;    (* 失败时的净损失率 (Downside ratio, 通常为 -1.0) *)
  }

  (* 计算最优分配比例 f* *)
  (* 公式: $$f^* = \frac{p}{b} - \frac{q}{a}$$ 其中 a=loss_factor, b=win_factor *)
  let get_f_star (rp : risk_params) =
    let q = 1.0 -. rp.p_win in
    let b = rp.alpha in
    let a = abs_float rp.beta in
    let f_star = (rp.p_win /. a) -. (q /. b) in
    (* 约束映射：确保 f \in [0, 1] *)
    Float.max 0.0 (Float.min f_star 1.0)

  (* 计算当前节点的头寸大小 (Notional Position Size) *)
  let calc_notional strat rp nav =
    let f = match strat with
      | K_Opt -> get_f_star rp
      | F_Const f_val -> f_val
      | Omega -> 1.0
    in
    f *. nav

  (* 状态演化：执行单次随机试验 *)
  let step rp notional =
    if Random.float 1.0 < rp.p_win then
      notional *. rp.alpha
    else
      notional *. rp.beta

  (* 递归执行轨迹模拟 (Trajectory Simulation) *)
  let simulate_path strat rp nav_0 steps =
    let rec iter nav acc i =
      if i <= 0 || nav <= 1e-6 then (nav, List.rev acc)
      else
        let pos = calc_notional strat rp nav in
        let pnl = step rp pos in
        let nav_next = nav +. pnl in
        iter nav_next (nav_next :: acc) (i - 1)
    in
    iter nav_0 [nav_0] steps

end

(* 性能评估模块 *)
module Backtest = struct
  open KellyEngine

  let run_mc_sim rp nav_0 steps trials =
    Random.self_init ();
    let strats = [K_Opt; F_Const 0.1; F_Const 0.5; Omega] in

    List.iter (fun s ->
      let final_navs = Array.init trials (fun _ ->
        let (v_f, _) = simulate_path s rp nav_0 steps in v_f
      ) in

      (* 计算统计量 *)
      let mu = (Array.fold_left (+.) 0.0 final_navs) /. (float_of_int trials) in
      let max_v = Array.fold_left Float.max 0.0 final_navs in
      let ruin_count = Array.fold_left (fun acc x -> if x <= 0.1 then acc + 1 else acc) 0 final_navs in
      let ruin_prob = (float_of_int ruin_count) /. (float_of_int trials) in

      let s_name = match s with
        | K_Opt -> "Kelly_Opt"
        | F_Const f -> Printf.sprintf "Const_%.2f" f
        | Omega -> "Omega_Full"
      in

      Printf.printf "[%s] E[NAV]: %.2f | Max: %.2f | Ruin_Prob: %.2f%%\n" 
        s_name mu max_v (ruin_prob *. 100.0)
    ) strats
end

(* 入口函数 *)
let () =
  let market = { KellyEngine.p_win = 0.55; alpha = 1.0; beta = -1.0 } in
  Printf.printf "--- 凯利准则多路径仿真分析 ---\n";
  Printf.printf "最优分配比例 f*: %.4f\n\n" (KellyEngine.get_f_star market);
  Backtest.run_mc_sim market 1000.0 50 2000

