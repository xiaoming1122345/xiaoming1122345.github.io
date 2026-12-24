# Hadoop 3.3.5 + HBase 2.5.4 实验手册

面向朋友的双系统 Ubuntu Linux：远程进入终端，搭建伪分布式 Hadoop/HBase，并完成 HDFS、MapReduce、HBase 三个入门实验。

## 0. 版本结论

| 组件 | 选择 | 原因 |
|---|---:|---|
| Hadoop | 3.3.5 | HDFS 与 MapReduce 主体；不要用截图里的 3.1.3 配 HBase 2.5.x |
| HBase | 2.5.4 | 官方兼容矩阵支持 Hadoop 3.3.5+；Hadoop 3.1.x 对 HBase 2.5.x 不支持 |
| JDK | 8 或 11 | 教程按 JDK 8；脚本优先用清华镜像的 Adoptium JDK 8，避免 Oracle 登录/下载限制 |
| Ubuntu | 18.04/20.04/22.04/24.04 | 教程原文覆盖 16.04 到 22.04；24.04 同样可按此思路安装 |

关键修正：截图里的 Hadoop 3.1.3 教程不适合配 HBase 2.5.4。这里统一用 Hadoop 3.3.5。

## 1. 远程控制：Tailscale + SSH

推荐 Tailscale + openssh-server。不用公网 IP，也不用手动做 frp/Cloudflare 内网穿透。

朋友 Linux 上执行：

```bash
sudo apt update
sudo apt install -y openssh-server curl
curl -fsSL https://tailscale.com/install.sh | sh
sudo systemctl enable --now ssh
sudo tailscale up
```

`sudo tailscale up` 会输出一个登录链接。把链接发给控制端，用同一个 GitHub/Microsoft 账号授权登录；朋友机器就会加入同一个 Tailscale 网络。然后执行：

```bash
tailscale ip -4
```

会得到 `100.x.x.x` 地址。建议不要用朋友本人的账号密码，单独建临时账号：

```bash
sudo adduser labuser
sudo usermod -aG sudo labuser   # 只有需要安装软件时才给 sudo
```

控制端 Windows 安装 Tailscale 并登录同一账号，然后在 PowerShell 执行：

```powershell
ssh labuser@100.x.x.x
```

做完实验删除账号：

```bash
sudo deluser --remove-home labuser
```

补充：tmate 曾经是免注册临时共享终端方案，但目前其公共服务域名无法解析，本手册不再推荐。

## 2. 一键安装 Hadoop + HBase

在朋友 Linux 终端执行：

```bash
wget -O setup.sh https://xiaoming1122345.github.io/hadoop-hbase-lab/setup-hadoop-hbase.sh
bash setup.sh
```

脚本会做这些事：

- 安装 openssh-server、curl、wget、vim 等基础组件
- 配置 localhost 免密 SSH
- 安装 JDK 8
- 安装 Hadoop 3.3.5 到 `/usr/local/hadoop`
- 配置 Hadoop 伪分布式 `core-site.xml` / `hdfs-site.xml`
- 首次格式化 NameNode
- 安装 HBase 2.5.4 到 `/usr/local/hbase`
- 配置 HBase 伪分布式 `hbase-site.xml` / `hbase-env.sh`

下载量约 1.1GB，耐心等。安装完成后执行：

```bash
source ~/.bashrc
start-dfs.sh
start-yarn.sh
start-hbase.sh
jps
```

`jps` 应看到 NameNode、DataNode、SecondaryNameNode、ResourceManager、NodeManager、HMaster、HRegionServer、HQuorumPeer 等进程。进程数量可能因版本略有差别，重点是 HDFS 和 HBase 进程都存在。

启动/关闭顺序固定：

```text
启动：Hadoop -> HBase
关闭：HBase -> Hadoop
```

关闭命令：

```bash
stop-hbase.sh
stop-yarn.sh
stop-dfs.sh
```

下次开机不需要重新格式化 NameNode，只要重新 `start-dfs.sh` 和 `start-hbase.sh`。

## 3. HDFS 速查

HDFS 是 Hadoop 自带的分布式文件系统，不需要单独安装。第一次使用时先建当前用户的 HDFS 用户目录；如果当前用户名不是 `hadoop`，把路径里的 `hadoop` 换成实际用户名：

```bash
hdfs dfs -mkdir -p /user/$(whoami)
```

常用命令：

```bash
# 查看用户目录
hdfs dfs -ls /user/$(whoami)

# 建目录；相对路径 input 实际是 /user/当前用户名/input
hdfs dfs -mkdir input

# 上传、查看、下载、删除
hdfs dfs -put ./wordfile1.txt input
hdfs dfs -cat input/wordfile1.txt
hdfs dfs -get input/wordfile1.txt ./wordfile1.back.txt
hdfs dfs -rm -r input

# 查看某个命令帮助
hdfs dfs -help put
```

HDFS Web 界面在朋友机器上是 `http://localhost:9870`。如果从自己的电脑远程看，先做端口转发：

```bash
ssh -L 9870:localhost:9870 -L 16010:localhost:16010 labuser@100.x.x.x
```

然后本机浏览器打开：

- HDFS: `http://localhost:9870`
- HBase: `http://localhost:16010`

## 4. MapReduce：WordCount 实验

MapReduce 的核心流程：

```text
输入文本 -> Map 输出 (单词, 1) -> 按单词分组 -> Reduce 累加 -> 输出词频
```

命令行版实验：

```bash
cd ~
cat > wordfile1.txt <<'EOF'
I love Spark
I love Hadoop
EOF
cat > wordfile2.txt <<'EOF'
Hadoop is good
Spark is fast
EOF

hdfs dfs -rm -r input output 2>/dev/null || true
hdfs dfs -mkdir input
hdfs dfs -put ./wordfile1.txt ./wordfile2.txt input
hadoop jar /usr/local/hadoop/share/hadoop/mapreduce/hadoop-mapreduce-examples-*.jar wordcount input output
hdfs dfs -cat output/part-r-00000
```

预期结果：

```text
Hadoop  2
I       2
Spark   2
fast    1
good    1
is      2
love    2
```

注意：输出目录必须不存在。再次运行前执行：

```bash
hdfs dfs -rm -r output
```

教程里的 Eclipse 打包流程不是入门必需；先把命令行版跑通，再做 Java API/Eclipse 版本。

## 5. HBase Shell 实验

HBase 是面向列族的分布式数据库。行键不需要单独创建；`put` 的第一个参数是表名，第二个参数就是行键。

进入 Shell：

```bash
start-dfs.sh
start-hbase.sh
hbase shell
```

建表、增删改查：

```bash
create 'student','Sname','Ssex','Sage','Sdept','course'
put 'student','95001','Sname','LiYing'
put 'student','95001','Ssex','Male'
put 'student','95001','course:math','80'
get 'student','95001'
scan 'student'
delete 'student','95001','Ssex:'
deleteall 'student','95001'
disable 'student'
drop 'student'
exit
```

查询历史版本需要先在建表时指定版本数，例如：

```bash
create 'teacher',{NAME=>'username',VERSIONS=>5}
put 'teacher','91001','username','Mary'
put 'teacher','91001','username','Mary1'
get 'teacher','91001',{COLUMN=>'username',VERSIONS=>5}
```

## 6. 常见错误

| 现象 | 处理 |
|---|---|
| `Error: JAVA_HOME is not set` | 执行 `source ~/.bashrc`；仍报错就检查 `hadoop-env.sh` 和 `hbase-env.sh` 里的 `JAVA_HOME` |
| `ssh localhost` 仍要密码 | 公钥没写入 `~/.ssh/authorized_keys`，或 `.ssh` 权限不对；可重跑安装脚本 |
| `Output directory already exists` | 执行 `hdfs dfs -rm -r output` 后重跑 |
| `找不到或无法加载主类 org.apache.hadoop.mapreduce.v2.app.MRAppMaster` | YARN 缺少 MapReduce classpath；按手册配置 `mapred-site.xml` 后重启 `stop-yarn.sh && start-yarn.sh` |
| `jps` 没有 NameNode/DataNode | 看 `/usr/local/hadoop/logs` 下最新 `.log` 文件末尾；不要随便重新格式化，格式化会清空 HDFS |
| `namenode is running as process ...` | 机器已有旧 Hadoop 进程；先 `jps` 确认，再按 PID 停止旧进程并删除 `/tmp/hadoop-用户名-*.pid` |
| `无法获得锁 /var/lib/dpkg/lock-frontend` | 通常是系统自动更新正在运行；等几分钟重试，不要直接删除锁文件 |
| HBase shell 开头显示 2.2.2 | 机器有旧版 HBase；先停止并备份 `/usr/local/hbase`，安装/解压 2.5.4 后再启动 |
| `ServerNotRunningYet` / `No meta znode`，master 日志有 `object is not an instance of declaring class` | AsyncFS WAL 与 Hadoop patch 版本不兼容；在 `hbase-site.xml` 设置 `hbase.wal.provider=filesystem` 后重启 HBase |
| HBase shell 反复报 `localhost/127.0.0.1:2181 连接被拒绝` | 内置 ZooKeeper 没起来或数据损坏；停 HBase 后清理 `/tmp/hbase-用户名/zookeeper` 和 pid 文件，再重启 |
| HMaster 启动后消失或报 hsync | 确认 `hbase-site.xml` 里 `hbase.unsafe.stream.capability.enforce=false` |
| 自己电脑打不开 `localhost:9870` | 这个 localhost 指朋友机器；用 SSH 端口转发，或在朋友机器浏览器打开 |

## 7. 资料来源

- [厦门大学数据库实验室：Hadoop 3.3.5 安装教程](https://dblab.xmu.edu.cn/blog/4193/)
- [厦门大学数据库实验室：HDFS 编程实践](https://dblab.xmu.edu.cn/blog/4230/)
- [厦门大学数据库实验室：MapReduce 编程实践](https://dblab.xmu.edu.cn/blog/4289/)
- [厦门大学数据库实验室：HBase 2.5.4 安装和编程实践指南](https://dblab.xmu.edu.cn/blog/4252/)
- [Apache HBase 官方 Java/Hadoop 兼容矩阵](https://hbase.apache.org/docs/configuration/basic-prerequisites/)

本页是提炼后的学习笔记和实验命令，不复制原教程全文。截图中的 HBase 2.2.2 安装包不要用，实验目标是 HBase 2.5.4。
