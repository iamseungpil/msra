Hi Seungpil Lee,

Thanks for taking the time to interview with us. You have shown fast thinking and rich backgrounds on LLM RL related research. However, we still have some concerns about the implementation ability since you failed provided solutions to the problem during interview. Therefore, here is another coding problem to test your coding skills.

This is an open coding interview. You are given the following feature we would like you to implement. You can use any coding tool during the interview. And you can also communicate with me at any time during the interview.

In this report (__https://spotted-coconut-df8.notion.site/Stop-Wrestling-with-Your-Agent-RL-How-Youtu-Agent-Achieved-Stable-128-GPU-Scaling-Without-Breaking-2ca5e8f089ba80539a98c582b65e0233__), the Tencent team says that "Filtering "Void" and "Unexpected" Tool-call Turns" can be helpful.

1. Submit a PR to current agent-lightning project to implement this feature before this Sunday, and making this feature enabled via a config parameter in this PR. The submitted PR should contain performance curves before and after the feature is enabled, with a simple task and a simple model. You can discuss the task and model choice with me, or you can select one to start directly. Results to prove that the feature taking effect and not having large negative impact to the performance are enough.

2. (Bonus) Log some numbers like how many turns are filtered during training.

3. (Bonus) Provide a document contains your understanding to this filtering design, such as the relationship between filtered turns and the final performance, what aspects will this modification change to learning behavior, …

4. (Bonus) Can you propose some better way to handle these void turns?

It is okay that you do not accept such kind of interview. Please communicate with me if you have any question or any issue!

Best Regards,
Xufang
