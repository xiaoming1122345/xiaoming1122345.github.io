#!/usr/bin/env bash
set -euo pipefail

HADOOP_VERSION="3.3.5"
HBASE_VERSION="2.5.4"
HADOOP_HOME="/usr/local/hadoop"
HBASE_HOME="/usr/local/hbase"
JAVA_HOME="/usr/lib/jvm/jdk8"
USER_NAME="$(id -un)"
DOWNLOAD_DIR="$HOME/hadoop-hbase-downloads"

mkdir -p "$DOWNLOAD_DIR"

apt_retry() {
  local attempts=0
  until sudo "$@"; do
    attempts=$((attempts + 1))
    if [ "$attempts" -ge 60 ]; then
      echo "apt 命令多次失败：$*" >&2
      return 1
    fi
    echo "apt/dpkg 正被占用或网络暂时失败，5 秒后重试..."
    sleep 5
  done
}

echo "==> 安装基础组件"
if dpkg -s curl wget tar vim openssh-server ca-certificates >/dev/null 2>&1; then
  echo "基础组件已安装，跳过 apt"
else
  apt_retry apt-get update
  apt_retry apt-get install -y curl wget tar vim openssh-server ca-certificates
fi
sudo systemctl enable --now ssh 2>/dev/null || true

echo "==> 配置 localhost 免密 SSH"
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
if [ ! -f "$HOME/.ssh/id_ed25519" ]; then
  ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519"
fi
touch "$HOME/.ssh/authorized_keys"
if ! grep -qF "$(cat "$HOME/.ssh/id_ed25519.pub")" "$HOME/.ssh/authorized_keys"; then
  cat "$HOME/.ssh/id_ed25519.pub" >> "$HOME/.ssh/authorized_keys"
fi
chmod 600 "$HOME/.ssh/authorized_keys"
ssh-keyscan -H localhost 127.0.0.1 >> "$HOME/.ssh/known_hosts" 2>/dev/null || true

echo "==> 安装 JDK 8"
if [ ! -x "$JAVA_HOME/bin/java" ]; then
  if ! wget -c -O "$DOWNLOAD_DIR/jdk8.tar.gz" \
    "https://mirrors.tuna.tsinghua.edu.cn/Adoptium/8/jdk/x64/linux/OpenJDK8U-jdk_x64_linux_hotspot_8u514b01.tar.gz"; then
    rm -f "$DOWNLOAD_DIR/jdk8.tar.gz"
    wget -c -O "$DOWNLOAD_DIR/jdk8.tar.gz" \
      "https://corretto.aws/downloads/latest/amazon-corretto-8-x64-linux-jdk.tar.gz"
  fi
  JDK_TOP="$( (tar -tzf "$DOWNLOAD_DIR/jdk8.tar.gz" | head -1 | cut -d/ -f1) 2>/dev/null || true )"
  if [ -z "$JDK_TOP" ]; then
    echo "JDK 压缩包损坏或无法读取，请删除 $DOWNLOAD_DIR/jdk8.tar.gz 后重跑脚本" >&2
    exit 1
  fi
  sudo mkdir -p /usr/lib/jvm
  sudo tar -xzf "$DOWNLOAD_DIR/jdk8.tar.gz" -C /usr/lib/jvm
  sudo ln -sfn "/usr/lib/jvm/$JDK_TOP" "$JAVA_HOME"
fi

echo "==> 写入环境变量"
if ! grep -qF '# >>> hadoop-hbase-lab >>>' "$HOME/.bashrc"; then
  cat >> "$HOME/.bashrc" <<'EOF'
# >>> hadoop-hbase-lab >>>
export JAVA_HOME=/usr/lib/jvm/jdk8
export HADOOP_HOME=/usr/local/hadoop
export HBASE_HOME=/usr/local/hbase
export HADOOP_COMMON_LIB_NATIVE_DIR=$HADOOP_HOME/lib/native
export PATH=$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$HBASE_HOME/bin:$PATH
# <<< hadoop-hbase-lab <<<
EOF
fi
export JAVA_HOME
export HADOOP_HOME
export HBASE_HOME
export HADOOP_COMMON_LIB_NATIVE_DIR="$HADOOP_HOME/lib/native"
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$HBASE_HOME/bin:$PATH"

echo "==> 安装 Hadoop $HADOOP_VERSION"
if [ ! -x "$HADOOP_HOME/bin/hadoop" ]; then
  wget -c -O "$DOWNLOAD_DIR/hadoop.tar.gz" \
    "https://mirrors.huaweicloud.com/apache/hadoop/common/hadoop-$HADOOP_VERSION/hadoop-$HADOOP_VERSION.tar.gz" || \
  wget -c -O "$DOWNLOAD_DIR/hadoop.tar.gz" \
    "https://archive.apache.org/dist/hadoop/common/hadoop-$HADOOP_VERSION/hadoop-$HADOOP_VERSION.tar.gz"
  sudo tar -xzf "$DOWNLOAD_DIR/hadoop.tar.gz" -C /usr/local
  if [ ! -e "$HADOOP_HOME" ]; then
    sudo mv "/usr/local/hadoop-$HADOOP_VERSION" "$HADOOP_HOME"
  fi
  sudo chown -R "$USER_NAME:$USER_NAME" "$HADOOP_HOME"
else
  INSTALLED_HADOOP_VERSION="$("$HADOOP_HOME/bin/hadoop" version 2>/dev/null | sed -n '1s/^Hadoop //p')"
  case "$INSTALLED_HADOOP_VERSION" in
    3.3.*) echo "检测到已安装 Hadoop $INSTALLED_HADOOP_VERSION，继续使用" ;;
    *)
      echo "已存在 /usr/local/hadoop，但版本是 '$INSTALLED_HADOOP_VERSION'，不是兼容的 3.3.x。请先备份/移走后重跑。" >&2
      exit 1
      ;;
  esac
fi

echo "==> 配置 Hadoop 伪分布式"
cat > "$HADOOP_HOME/etc/hadoop/core-site.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>hadoop.tmp.dir</name>
    <value>file:/usr/local/hadoop/tmp</value>
  </property>
  <property>
    <name>fs.defaultFS</name>
    <value>hdfs://localhost:9000</value>
  </property>
</configuration>
EOF

cat > "$HADOOP_HOME/etc/hadoop/hdfs-site.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>dfs.replication</name>
    <value>1</value>
  </property>
  <property>
    <name>dfs.namenode.name.dir</name>
    <value>file:/usr/local/hadoop/tmp/dfs/name</value>
  </property>
  <property>
    <name>dfs.datanode.data.dir</name>
    <value>file:/usr/local/hadoop/tmp/dfs/data</value>
  </property>
</configuration>
EOF

cat > "$HADOOP_HOME/etc/hadoop/mapred-site.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>mapreduce.framework.name</name>
    <value>yarn</value>
  </property>
  <property>
    <name>mapreduce.application.classpath</name>
    <value>/usr/local/hadoop/share/hadoop/mapreduce/*:/usr/local/hadoop/share/hadoop/mapreduce/lib/*</value>
  </property>
</configuration>
EOF

cat > "$HADOOP_HOME/etc/hadoop/yarn-site.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>yarn.nodemanager.aux-services</name>
    <value>mapreduce_shuffle</value>
  </property>
  <property>
    <name>yarn.resourcemanager.hostname</name>
    <value>localhost</value>
  </property>
</configuration>
EOF

if ! grep -qF 'export JAVA_HOME=/usr/lib/jvm/jdk8' "$HADOOP_HOME/etc/hadoop/hadoop-env.sh"; then
  printf '\nexport JAVA_HOME=/usr/lib/jvm/jdk8\n' >> "$HADOOP_HOME/etc/hadoop/hadoop-env.sh"
fi

if [ ! -d "$HADOOP_HOME/tmp/dfs/name/current" ]; then
  echo "==> 首次格式化 NameNode"
  hdfs namenode -format -force
else
  echo "==> NameNode 已格式化，跳过"
fi

echo "==> 安装 HBase $HBASE_VERSION"
if [ ! -x "$HBASE_HOME/bin/hbase" ]; then
  wget -c -O "$DOWNLOAD_DIR/hbase.tar.gz" \
    "https://mirrors.huaweicloud.com/apache/hbase/$HBASE_VERSION/hbase-$HBASE_VERSION-bin.tar.gz" || \
  wget -c -O "$DOWNLOAD_DIR/hbase.tar.gz" \
    "https://archive.apache.org/dist/hbase/$HBASE_VERSION/hbase-$HBASE_VERSION-bin.tar.gz"
  sudo tar -xzf "$DOWNLOAD_DIR/hbase.tar.gz" -C /usr/local
  if [ ! -e "$HBASE_HOME" ]; then
    sudo mv "/usr/local/hbase-$HBASE_VERSION" "$HBASE_HOME"
  fi
  sudo chown -R "$USER_NAME:$USER_NAME" "$HBASE_HOME"
else
  INSTALLED_HBASE_VERSION="$("$HBASE_HOME/bin/hbase" version 2>/dev/null | sed -n '1s/^HBase //p')"
  case "$INSTALLED_HBASE_VERSION" in
    2.5.*) echo "检测到已安装 HBase $INSTALLED_HBASE_VERSION，继续使用" ;;
    *)
      echo "已存在 /usr/local/hbase，但版本是 '$INSTALLED_HBASE_VERSION'，不是实验要求的 2.5.x。请先备份/移走后重跑。" >&2
      exit 1
      ;;
  esac
fi

echo "==> 配置 HBase 伪分布式"
cat > "$HBASE_HOME/conf/hbase-site.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <property>
    <name>hbase.rootdir</name>
    <value>hdfs://localhost:9000/hbase</value>
  </property>
  <property>
    <name>hbase.cluster.distributed</name>
    <value>true</value>
  </property>
  <property>
    <name>hbase.unsafe.stream.capability.enforce</name>
    <value>false</value>
  </property>
  <property>
    <name>hbase.wal.provider</name>
    <value>filesystem</value>
  </property>
</configuration>
EOF

if ! grep -qF '# >>> hadoop-hbase-lab hbase-env >>>' "$HBASE_HOME/conf/hbase-env.sh"; then
  cat >> "$HBASE_HOME/conf/hbase-env.sh" <<'EOF'

# >>> hadoop-hbase-lab hbase-env >>>
export JAVA_HOME=/usr/lib/jvm/jdk8
export HBASE_CLASSPATH=/usr/local/hbase/conf
export HBASE_MANAGES_ZK=true
# <<< hadoop-hbase-lab hbase-env <<<
EOF
fi

echo
echo "安装完成。现在执行："
echo "  source ~/.bashrc"
echo "  start-dfs.sh"
echo "  start-yarn.sh"
echo "  start-hbase.sh"
echo "  jps"
echo "应看到 NameNode、DataNode、SecondaryNameNode、HMaster/HRegionServer/HQuorumPeer 等进程。"
echo "HDFS Web 界面：http://localhost:9870"
