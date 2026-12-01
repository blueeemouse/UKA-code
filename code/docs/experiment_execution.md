# 实验命令执行规范

## tmux 中发送长命令时的变量展开

通过 `tmux send-keys` 发送命令时，命令可能经历两层 shell：发送命令的外层 shell，以及 tmux 窗口内真正执行实验的 shell。若直接发送 `$R`、`${RID}` 等变量，外层 shell 可能先把它们展开为空字符串，导致参数被截断或错位。例如：

```bash
--output-dir "$R"
```

可能实际变成：

```bash
--output-dir ""
```

这类错误会让实验在错误的输出目录启动，甚至在参数解析阶段失败。

约定如下：

1. 最稳妥的正式实验命令直接使用绝对路径，例如 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，避免二次展开。
2. 必须使用变量时，在 tmux 窗口内部先定义变量，并确保发送过程不会由外层 shell 展开：

   ```bash
   R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; \
   test -d "$R" && \
   python ... --output-dir "$R"
   ```

3. 长命令优先保持为单行；需要换行时，每一行末尾必须有反斜杠 `\`，否则下一行会被当成新的 shell 命令。
4. 正式队列使用 `&&` 串联，并在首个实验前检查配置文件和输出目录；前一个实验失败时不继续执行后续实验。
5. 发送后立即检查 tmux 窗口，确认日志中出现正确的 config、dataset、run ID 和 output directory；不能仅凭窗口存在判断实验已经正确启动。

本规范源于 GraphRAG-Bench 正式队列的一次实际失误：第一版命令中的 `$R` 被外层 shell 提前展开，造成 `--output-dir` 为空；该进程已停止，随后改用绝对路径重新发送。该问题不涉及方法代码或数据结果。
