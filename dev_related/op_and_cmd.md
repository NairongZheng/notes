- [Linux](#linux)
  - [Linux目录结构](#linux目录结构)
  - [安装](#安装)
  - [shell 配置](#shell-配置)
  - [查看信息](#查看信息)
  - [文件操作](#文件操作)
  - [网络端口操作](#网络端口操作)
  - [文本处理命令](#文本处理命令)
  - [Linux用户和组管理](#linux用户和组管理)
    - [用户管理](#用户管理)
    - [组管理](#组管理)
    - [权限管理](#权限管理)
  - [其他操作或问题](#其他操作或问题)
- [MacOS](#macos)
  - [设置](#设置)
  - [安装](#安装-1)
  - [iterm2](#iterm2)
- [Windows](#windows)
  - [windows目录结构](#windows目录结构)
  - [查看信息](#查看信息-1)
  - [网络端口操作](#网络端口操作-1)
  - [其他操作](#其他操作)
  - [MobaXterm](#mobaxterm)
- [APPs](#apps)


# Linux

## Linux目录结构

```plaintext
/                       # 根目录，所有文件和目录的起始点
├── bin/                # 基本二进制命令，所有用户都可用的工具（如 ls, cp, mv 等）
├── boot/               # 启动文件，包含内核和启动加载程序的配置文件（如 vmlinuz, grub）
├── dev/                # 设备文件，代表硬件设备（如 /dev/sda, /dev/null）
├── etc/                # 系统配置文件，存储系统的配置文件（如 /etc/passwd, /etc/fstab）
├── home/               # 用户家目录，每个用户的个人文件（如 /home/username）
├── lib/                # 系统共享库文件，供程序运行时使用（如 libc.so, libm.so）
├── lost+found/         # 文件系统恢复目录，用于存放 fsck 恢复的文件
├── media/              # 可移动设备挂载点（如 USB, CD/DVD 挂载）
├── mnt/                # 临时挂载点，用于系统管理员挂载外部文件系统
├── opt/                # 第三方应用程序，通常为不依赖包管理器的安装软件
├── proc/               # 虚拟文件系统，包含内核和进程信息（如 /proc/cpuinfo, /proc/[pid]）
├── root/               # root 用户的家目录，系统管理员的个人文件
├── run/                # 运行时数据，存储系统当前会话的临时文件（如 PID 文件、锁文件）
├── sbin/               # 系统管理命令，供管理员（root 用户）使用（如 fsck, shutdown）
├── srv/                # 服务数据，存储由系统提供的服务的数据（如 /srv/ftp, /srv/http）
├── sys/                # 虚拟文件系统，提供系统硬件信息和内核参数
├── tmp/                # 临时文件，存储临时数据，系统重启时会清空
├── usr/                # 用户级程序和数据，包含大部分应用程序和共享文件
│   ├── bin/            # 用户命令二进制文件，会被包管理器（apt、dnf、yum等）管理的用户程序（如 /usr/bin/ls, /usr/bin/gcc）
│   ├── lib/            # 用户程序的库文件（如 /usr/lib/libc.so）
│   ├── share/          # 共享文件，如文档、图标等（如 /usr/share/man）
│   ├── local/          # 本地安装的软件目录，不由系统包管理器如apt等控制（如源码安装的软件）
│   │   ├── bin/        # 用户手动编译/安装的可执行文件目录，优先级通常高于 /usr/bin（如 /usr/local/bin/myapp）
│   │   ├── lib/        # 用户手动安装程序的库文件（如 /usr/local/lib/libmylib.so）
├── var/                # 可变数据，存储日志、缓存、邮件队列等数据
│   ├── log/            # 日志文件（如 /var/log/syslog）
│   ├── spool/          # 打印队列或邮件队列（如 /var/spool/mail）
│   └── cache/          # 应用程序缓存（如 /var/cache/apt）
```

## 安装

**安装常用命令行工具**

```shell
apt install -y curl                 # curl
apt install -y wget                 # wget
apt install -y vim                  # vim
apt install -y less                 # less
apt install -y git                  # git
apt install -y ssh                  # ssh，客户端
apt install -y openssh-server       # sshd，服务端
apt install -y screen               # screen
apt install -y tmux                 # tmux
apt install -y htop                 # htop
apt install -y lsof                 # lsof
apt install -y tree                 # tree
apt install -y cmake                # cmake
apt install -y build-essential      # make、gcc/g++、其他编译器依赖
apt install -y netcat               # netcat(nc)
apt install -y telnet               # telnet
apt install -y iputils-ping         # ping等工具
apt install -y net-tools            # ifconfig、netstat等
apt install -y iproute2             # 网络工具如ip（iproute2已取代了net-tools）
apt install -y socat                # 端口转发（docker容器可以临时用用挺好用）
apt install -y cloc                 # 统计代码量的工具
```

**安装 nvm**

```shell
# 安装nvm (Node Version Manager)
git clone https://github.com/nvm-sh/nvm.git ~/.nvm
echo 'export NVM_DIR="$HOME/.nvm"' >> ~/.bashrc
echo '[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"' >> ~/.bashrc
source ~/.bashrc
# 安装nodejs
nvm ls-remote           # 查看可安装的包版本
nvm install 18.18.2
nvm use 18.18.2
nvm alias default 18.18.2
    # nvm list: 查看nvm
    # node -v: 查看nodejs版本
    # npm -v: 查看npm版本
```

## shell 配置

**环境变量语法**

```bash
# export PATH=$PATH:<new_path>    # 无引号，带空格路径会出错
# export PATH=$PATH:"<new_path>"  # 没错，但是自定义的在最后，使用的时候还是用到了前面的版本
export PATH="<new_path>:$PATH"    # 推荐将自定义工具路径加到 PATH 前面
```

**bash 配置**

```shell
# 如果只用 bash 的话，～/.bashrc 可以直接 copy
cp /etc/skel/.bashrc ~/.bashrc
```

**zsh 配置**

```shell
# 安装 oh-my-zsh (会自动生成 ～/.zshrc)
sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)"
# 安装自动补全增强
git clone https://github.com/zsh-users/zsh-autosuggestions ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions
# 安装语法高亮
git clone https://github.com/zsh-users/zsh-syntax-highlighting ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting

# 然后在 ～/.zshrc 里面添加以下配置
# plugins=(git zsh-autosuggestions zsh-syntax-highlighting)

# 想把命令提示符改成绝对路径的话，可以到 oh-my-zsh 使用的主题里面改，如：
# vim ~/.oh-my-zsh/themes/$ZSH_THEME.zsh-theme
PROMPT="%(?:%{$fg_bold[green]%}%1{➜%} :%{$fg_bold[red]%}%1{➜%} ) %{$fg[cyan]%}%d%{$reset_color%}"
# 这边本来是 `%c`，改成 `%d` 就是绝对路径了
```

**初始化文件追加示例**

```shell
# 一些设置可以放在单独的文件，然后在 ~/.zshrc 等 dotfiles 里面 source 防止误删

# 添加环境变量
export PATH=$HOME/.local/bin:$PATH
# 设置终端提示符样式
PS1="\n\e[1;37m[\e[m\e[1;32m\u\e[m\e[1;33m@\e[m\e[1;35m\h\e[m:\e[m\$PWD\e[m\e[1;37m]\e[m\e[1;36m\e[m\n$ "
# 设置中文编码
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
# 禁止分页显示
export PAGER=cat
export MANPAGER=cat
export GIT_PAGER=cat
# 设置 alias
alias git-log='git log --pretty=oneline --all --graph --abbrev-commit'
# 其他操作
conda activate dev
```

## 查看信息

**查看系统相关信息**

```bash
# 1. 查看linux版本等信息：cat /etc/os-release
# 2. 查看当前使用的shell
    # echo $SHELL：系统中该账户默认登陆的shell
    # echo $0：当前正在执行的shell或者脚本
    # 有可能是在zsh中运行bash，那么 $SHELL=zsh, $0=bash
# 3. 查看当前shell的PID：echo $$
# 4. 查看内存：free -h
# 5. 查看系统系统区域设置（语言、字符编码、日期格式等）：locale
# 6. 查看系统支持语言：locale -a
# 7. 查看系统时间：date
```

**查看包信息**

```shell
# 查看所有版本的包
which -a <包名>
type -a <包名>
    # 二者有点区别，which 主要是看 $PATH，type 比较全
```

**查看进程信息**

```bash
ps -ef  # 用来看系统资源占用（CPU/MEM）
ps aux  # 用来查找/过滤/分析进程关系（谁启动了谁）

cat /proc/[PID]/cgroup  # 查看[PID]进程所属的 cgroup（控制组） 信息

# 如果输出如下，说明该进程运行在容器中
# 12:memory:/docker/6df812fd3dfe5c3b8cfa934c3d3f2c0c25a7c91ef59f6d5b2fffc3a75a18d48c
# 11:cpu,cpuacct:/docker/6df812fd3dfe5c3b8cfa934c3d3f2c0c25a7c91ef59f6d5b2fffc3a75a18d48c
# 10:cpuset:/docker/6df812fd3dfe5c3b8cfa934c3d3f2c0c25a7c91ef59f6d5b2fffc3a75a18d48c
# ...

# 如果如下，说明不是运行在容器中
# 12:memory:/
# 11:cpu,cpuacct:/
# 10:cpuset:/
# ...
```

**查看文件系统的磁盘空间使用情况 df (Disk Free)**

```bash
df -h
    # -h：以人类可读的格式显示（GB、MB、KB）。
    # -T：显示文件系统的类型。
    # -a：显示所有文件系统，包括那些 0 字节的。
    # -l：只显示本地文件系统，不包括网络挂载的。
    # -i：显示 inode 使用情况，而不是磁盘空间。
df -h ${file_path}
    # 可以直接查看这个文件/目录属于哪个空间
```

**查看文件或目录占用的磁盘空间 du (Disk Usage)**

```bash
du -sh ./*
    # -h：以人类可读的格式显示。
    # -s：只显示每个文件或目录的总计，而不列出子目录。
    # -a：显示所有文件和目录的大小，而不是仅显示目录。
    # -c：显示总和。
    # -d N：显示 N 层目录的大小。
    # --max-depth=N：限制递归的深度，N 是递归的层数。
    # -x：只计算同一个文件系统中的文件，不跨文件系统。
# 也可以使用 gdu，详见 `./shell.md#gdu`
```

**查看目录结构**

```bash
tree
    # -L n：限制显示的目录层级为 n 级。例如：tree -L 2
    # -I "<folder1>|<folder2>"：ignore 掉 folder1 跟 folder2
    # -d：只显示目录，不显示文件
    # -a：显示所有文件和目录，包括隐藏文件
    # -f：显示完整路径（从根目录开始的路径）。
```

**查看代码量**

```bash
cloc <proj_path>

# 显示类似如下（语言/文件数/空行数/注释行数/实际代码行数）：
-------------------------------------------------------------------------------
Language                     files          blank        comment           code
-------------------------------------------------------------------------------
JSON                            86            986              0         343291
Python                         180           6545           9527          87289
HTML                             1            749             10           4117
Markdown                         4            199              0           3215
C++                              4            176             54            850
Protocol Buffers                 9            126             67            558
C                                1            114             58            499
CMake                            9             64             26            334
Bourne Shell                    17             37             35            127
C/C++ Header                     2             20              0            118
make                             1             54             50            101
DOS Batch                        1              9              3             12
INI                              2              2              0              5
-------------------------------------------------------------------------------
SUM:                           317           9081           9830         440516
-------------------------------------------------------------------------------
```

## 文件操作

**软链接**

```shell
ln -s [options] <目标文件/目录> <链接名>
# ln -snv /path/to/target ./target
# 在当前文件夹创建一个名为 target 的软链接指向 /path/to/target
    # -s: 创建符号链接（软链接），默认不加 -s 创建硬链接
    # -n: 不跟随原来的软链接，把软链接本身当作普通文件来覆盖（加就完了）
    # -v: 显示详细信息，告诉你链接创建成功
```

**文件解压**

```bash
# 1. zip文件解压：unzip <filename>
# 2. tar文件解压：tar -xvf <filename>
# 3. tar.gz文件解压：tar -zxvf <filename>
# 4. gz文件解压：gzip -kd <filename>
# 5. rar文件解压：unrar x <filename>
# 6. 7z文件解压：7za x <filename>
```

**文件复制**

```bash
# 复制文件夹并排除特定子文件夹
rsync -av --exclude="<subfolder1>" --exclude="<subfolder2>" <source_dir> <destination_dir>
    # -a：归档模式，表示递归复制并保持文件属性
    # -v：详细模式，显示复制过程中的详细信息
# 如：rsync -av --exclude="*.T" --exclude="znr" --exclude=".git" ../up/bwy_v4/bwy ./
```

**文件校验**

```bash
md5sum <filename>       # md5
sha256sum <filename>    # sha256
```

**文件加密**

具体查看[gpg文件加密](../install_related/tools/gpg.md)

```bash
# 1. 安装gpg：`sudo apt install gnupg`
# 2. 加密文件：`gpg -c ${filename}`，输入两次密码，生成`${filename.gpg}`
# 3. 解密文件：`gpg -d ${filename.gpg} > ${filename}`
```

## 网络端口操作

**查看网络信息**

```bash
ip [OPTIONS] addr      # 查看ip地址信息
ip [OPTIONS] link      # 查看网卡信息
    # -br[ief]：简洁版
```

每种 IP/网卡通常代表什么：

| 接口名                    | 作用说明                                                       |
| ------------------------- | -------------------------------------------------------------- |
| `lo`                      | 本地回环接口，127.0.0.1，供本机自己通信用。                    |
| `eth0`, `ens33`, `ens160` | 有线网卡（物理或虚拟机的），通常连接局域网/互联网。            |
| `wlan0`                   | 无线网卡（Wi-Fi）。                                            |
| `docker0`                 | Docker 默认创建的网桥网络，容器用来和宿主机通信。              |
| `br-xxxxxxx`              | 用户创建的 Docker 自定义 bridge 网络。                         |
| `vethxxxxx`               | Docker 容器内部的虚拟网卡，一般是 veth 对，连接容器和 bridge。 |
| `virbr0`                  | KVM 虚拟机系统使用的虚拟桥接网卡。                             |
| `tun0`, `tap0`            | VPN 创建的虚拟网络接口，比如 OpenVPN。                         |


**查看端口使用情况**

```bash
netstat -tunlp
    # -t：(tcp) 仅显示tcp相关选项
    # -u：(udp)仅显示udp相关选项
    # -n：拒绝显示别名，能显示数字的全部转化为数字
    # -l：仅列出在Listen(监听)的服务状态
    # -p：显示建立相关链接的程序名
```

**查看端口监听状态**

```bash
# 查看端口监听状态
[sudo] lsof -i -P -n | grep LISTEN
    # 不使用sudo则只能查看当前用户
    # -i：显示与网络相关的文件
    # -P：显示端口号而不是服务名（ssh就是22之类的）
    # -n：不解析主机名（localhost就显示127.0.0.1之类的）

# 查看具体某端口状态
[sudo] lsof -i:<port>
```

**其他**

```bash
iptables -L             # 查看防火墙规则
telnet <ip> <port>      # 测试能否连上某<ip:port>
```

## 文本处理命令

**查看文件内容**

```bash
# head：查看文件前n行（默认前10行）
head [-n] <filename>
# tail：查看文件后n行
tail [-n] <filename>
tail [-f] <filename> # 实时查看文件内容（适用于不断刷新的日志文件）

# less：分页查看文件，空格可以翻页（非常非常好用）
less [-N] <filename>
    # -N：带行号
    # 进去之后，`G` 跳到文件结尾，`g` 跳到文件开头
```

**cat命令**

```shell
# 1. 显示文件内容，-n带行号
cat [-n] <filename>
# 2. 创建/写入文件（ctrl+d 完成写入）
cat [> || >>] <filename>    # > 覆盖写入; >> 追加写入

# 3. 使用 Here Document（多行一次性写入）
# <<EOF 表示输入直到标识符 EOF 为止。变量默认会被解析，可用 <<'EOF' 或者用双引号 "${para}" 禁止变量解析。
cat [> || >>] file.txt <<EOF
Line 1
Line 2
Line 3
EOF
```

**find查找文件**

```bash
find ${base_path} -name ${file_name} [options]
    # -name：按文件名匹配查找
    # -size：查找特定大小的文件。例如，-size +10M 查找大于 10MB 的文件，-size -10M 查找小于 10MB 的文件
    # -iname：不区分大小写进行查找
    # -type：按照文件类型查找。
        # -type f：文件
        # -type d：目录
        # -type l：符号链接文件
    # -perm：查找特定权限文件，如 -perm 755
    # -user：查找指定用户文件
    # -ls：列出详细信息
    # -o：逻辑运算的“或”，满足左边条件或右边条件，都算匹配。
```

**grep查找文本行**

（[正则表达式](./shell.md/#regexp)）

```bash
grep [OPTIONS] "<keyword>" <filename>
    # -v：反向匹配（排除指定内容）
    # -m <n>：显示匹配的前n个
    # -c：只显示匹配的个数，不显示内容
    # -i：忽略大小写查找
    # -n：显示行号
    # -r：递归查找某目录下的文件
    # -l：只显示匹配的文件名，不显示内容
    # 还可以匹配正则表达式 ``
    # -E：支持高阶正则表达式
```

**diff查看文件修改**

```bash
diff [options] ${floder1} ${folder2}
    # -r：递归比较目录
    # -q：只显示文件是否不同，不显示内容
    # -N：如果文件只在其中一个目录存在，也显示为差异（默认会跳过）
    # -w：忽略所有空格差异
    # -B：忽略空白行的差异
```

**sed文本流编辑**

```bash
sed [-i] 's/<old_content>/<new_content>/g' <filename>
    # -i：直接修改文件（没有-i则仅显示结果，不修改文件）
    # s：替换文本（默认替换每行第一个匹配）
    # g：行内全面替换
sed [-i] '/<content>/d' <filename>
    # -i：直接修改文件（没有-i则仅显示结果，不修改文件）
    # d：删除行
```

**awk处理结构化文本**

```bash
# 按列提取数据（空格或制表符分隔）
awk '{print $1}' <filename>  # 显示第一列
awk '{print $1, $3}' <filename>  # 显示第一列和第三列
# 查找包含 "<content>" 的行，并显示第二列
awk '/<content>/ {print $2}' <filename>
```

**cut按列提取文本**

```bash
cut -d ":" -f1,3 <filename>
    # -d：使用":"作为分隔符
    # -f：指定提取列数，第一列与第三列
```

**wc统计文件内容**

```bash
# 统计行数、单词数、字符数
wc [OPTIONS] <filename>
    # -l：仅统计行数
    # -w：仅统计单词数
    # -c：仅统计字符数
```

**tee将输出同时写入文件和终端**

```bash
# 将命令结果保存到文件，同时显示在终端
ls -l | tee <save_filename>
```

**综合使用案例**

```bash
# kill包含<content>的进程
ps aux | grep <content> | awk '{print $2}' | xargs kill -9
    # ps aux：获取所有进程
    # grep <content>：获取包含<content>的进程
    # awk '{print $2}'：获取这些进程的pid
    # xargs kill -9：将这些进程的pid作为kill -9的参数
# 删除带空格的文件名
find ${base_path} -name "*.log" -print0 | xargs -0 rm -f
    # -print0 和 -0 保证空格/特殊字符处理正确
```

## Linux用户和组管理

**文件介绍**

Linux的用户和组信息存储在以下文件中：
```bash
# /etc/passwd：存储所有用户的信息（用户名、UID、GID、主目录、启动Shell）。
    # 如damonzheng:x:1003:1003:damonzheng:/home/damonzheng:/bin/bash
    # damonzheng：用户名
    # x：密码占位符（真实密码存储在/etc/shadow）
    # 1003：用户ID（UID）
    # 1003：组ID（GID）
    # damonzheng：用户描述
    # /home/damonzheng：用户主目录
    # /bin/bash：用户默认shell
# /etc/shadow：存储用户的加密密码及账户安全信息（只有root能访问）。
# /etc/group：存储所有组的信息（组名、GID、组成员）。
    # 如sudo:x:27:ubuntu
    # sudo：组名
    # x：密码占位符（通常不使用）
    # 27：组ID（GID）
    # ubuntu：组成员（多个成员用,分隔）
# /etc/gshadow：存储组的加密密码和安全信息。
```

### 用户管理

**新建用户**
```bash
sudo useradd [OPTIONS] <user_name>
    # -M: 不创建 home 目录
    # -m: 创建 home 目录
    # -d: 指定 home 目录
    # -g: 指定 gid，主组
    # -G: 指定附加组
    # -u: 指定 uid
    # -s: 指定登录 shell

# 创建用户，并自动创建主目录
sudo useradd -m <user_name>
# 创建用户，并自动创建主目录，并指定默认shell为bash
sudo useradd -m -s /bin/bash <user_name>
# 创建用户，指定 UID 和 GID
sudo useradd -u <uid> -g <gid> <user_name>

# 创建用户，指定用户路径、id 和 shell
useradd -M -d /path/to/home/of/<username>  -u <uid> -s `which bash` <username>
```

**删除用户**
```bash
# 删除用户，但保留用户的主目录
sudo userdel <user_name>
# 删除用户，并同时删除其主目录
sudo userdel -r <user_name>
```

**修改用户**
```bash
# 修改用户名
sudo usermod -l <new_user_name> <old_user_name>
# 修改用户 UID
sudo usermod -u <uid> <user_name>
# 修改用户的主目录（同时移动文件）
sudo usermod -d /new/home/path -m <user_name>
# 修改用户默认 shell
sudo usermod -s /bin/zsh <user_name>
# 将用户添加到附加组（不影响主组）
sudo usermod -aG <group_name> <user_name>
# 修改用户的主组
sudo usermod -g <group_name> <user_name>
# 将<username>只加入<group1>, <group2>, <group3>组，并移除其他附加组（主组不变）。
sudo usermod -G <group1>,<group2>,<group3> <username>
```

**查看用户信息**
```bash
# 查询当前用户
whoami
# 查询所有已登录用户
who
# 查询当前活动用户
w
# 查看某个用户的详细信息
id <user_name>
# 查看系统所有用户（读取/etc/passwd文件）
cat /etc/passwd | cut -d: -f1
```

**切换用户**
```bash
# 以另一个用户的身份执行命令
su - <user_name>
```

**设置用户无需输入sudo密码**
```bash
# 按照以下顺序操作
# sudo visudo
# <%sudo ALL=(ALL:ALL) ALL>下面添加<your_username> ALL=(ALL) NOPASSWD:ALL
# ctrl + x 保存再回车就退出
# 或者直接用命令：sudo echo "<user_name> ALL=(ALL:ALL) NOPASSWD: ALL" >>/etc/sudoers
```

### 组管理

**创建组**
```bash
# 添加新组
sudo groupadd <group_name>
```

**删除组**
```bash
# 删除一个组
sudo groupdel <group_name>
```

**从组中移除用户**
```bash
# 从<group_name>组中 移除<user_name>用户。不会删除用户，只是移除其组成员身份。
sudo gpasswd -d <user_name> <group_name>
```

**查询组信息**
```bash
# 显示当前用户所属的所有组
groups
# 显示指定用户所属的所有组
groups <user_name>
# 显示组的详细信息
getent group <group_name>
# 查看某个组的所有用户
grep <group_name> /etc/group
```

### 权限管理

**文件权限基础**
```bash
drwxr-xr-x  2 user group  4096 Mar 10 06:28 example/
# d：文件类型（d 表示目录，- 表示普通文件）
# rwx：所有者权限（读、写、执行）
# r-x：所属组权限（读、执行）
# r-x：其他用户权限（读、执行）
# 2：硬链接数
# user：该目录的所有者
# group：该目录的所属组
```

**修改文件/目录权限**
```bash
# 修改文件权限（数字方式）
chmod [-R] 755 <file_or_dir>
# 修改文件权限（符号方式）
chmod [-R] u+rwx,g+rx,o+rx <file_or_dir>
```

**修改文件/目录的所有者**
```bash
# 修改文件的所有者
sudo chown [-R] <new_owner> <file_or_dir>
# 修改文件的所属组
sudo chown [-R] :<new_group> <file_or_dir>
# 修改文件的所有者和所属组
sudo chown [-R] <new_owner>:<new_group> <file_or_dir>
```

## 其他操作或问题

1. [重定向输出到黑洞](https://blog.csdn.net/longgeaisisi/article/details/90519690)：`> /dev/null 2>&1`
2. [linux中按上下左右键为什么变成\^\[\[A\^\[\[B\^\[\[C\^\[\[D](https://www.zhihu.com/question/31429658)：输入`reset`解决



# MacOS

## 设置

```shell
- 设置-触控板-光标与点按：轻点来点按
- 设置-鼠标：自然滚动
- 设置-辅助功能-指针控制-触控板选项：使用触控板进行拖移-三指拖移
- 访达-设置-边栏
- `caffeinate -i`可以让 mac 保持不睡眠状态
```

## 安装

**安装brew**

```shell
# 安装brew（中间是需要输入mac的密码的，安装也是需要等一会儿的
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
# 然后会提示“Next steps”，按照执行即可，我这里是
echo >> /Users/zhengnairong/.zprofile
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> /Users/zhengnairong/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"
```

**安装常用命令行工具**

```shell
brew install wget        # wget
brew install tmux        # tmux
brew install bash        # bash # 自带的/bin/bash版本低，可以使用这个命令安装新的bash，然后在～/.zshrc里面添加 export PATH="/opt/homebrew/bin:$PATH" 来使用新安装的bash
```

**安装docker**

```shell
# 安装
brew install --cask docker # --cask: 用于安装带有图形界面的桌面应用程序。macos需要使用这个来启动docker的守护进程
# 启动
open /Applications/Docker.app # 或者在电脑双击打开也行
```

## iterm2

1. 在选项卡之间进行切换：command+箭头

**option+箭头移动一个字词**

```shell
# 1. iTerm2 → Settings → Profiles → Keys → Key Bindings
# 2. 添加新的 Key Mapping（左下角的加号）
#     1. Keyboard Shortcut：Option+Left
#     2. Action：Send Escape Sequence
#     3. Esc+Sequence：输入 b
# 3. 同理 Option+Right → Esc+Sequence → f
# 4. 但是这种方式在vim下面会跟vim有冲突（主要是向右），就需要配置~/.vimrc，如下：

" 设置超时时间
set timeout
set timeoutlen=200

" 插入模式下按词移动
inoremap <Esc>b <C-o>b
inoremap <Esc>f <C-o>w

" 普通模式下也可以
nnoremap <Esc>b b
nnoremap <Esc>f w
```

**左键复制右键粘贴**

```shell
# 1. 左键复制到剪切板上，默认功能，具体在：Settings-General-Selection里面
# 2. 右键粘贴到剪切板：Settings-Pointer-Bindings，左下角点击添加，然后自己选择
```

**tmux**

由于iterm2比较灵活，这么设置完了之后，在tmux里面也是可以使用这些功能的。

我的tmux配置：

```shell
# 编辑文件: vim  ~/.tmux.conf

# 启用鼠标支持（选择文本、调整面板、切换窗口等）
set -g mouse on

# 自定义状态栏显示内容
set -g status-left "Session: #S | Windows: #W"
set -g status-right "Time: %H:%M:%S | Date: %Y-%m-%d"

# 设置xterm-keys
set -g xterm-keys on

# 保留会话，关闭时不会销毁
set -g destroy-unattached off
```

# Windows

## windows目录结构

```plaintext
C:\                                 # 系统盘（默认），存储 Windows 操作系统和应用程序
├── Program Files\                  # 默认安装目录，存放 64 位应用程序（如 C:\Program Files\Google\Chrome）
├── Program Files (x86)\            # 存放 32 位应用程序（仅在 64 位 Windows 上存在）
├── Windows\                        # 操作系统核心目录，包含 Windows 组件、配置和驱动
│   ├── System32\                   # 64 位系统核心文件，存储 DLL、EXE、驱动程序（如 cmd.exe, notepad.exe）
│   ├── SysWOW64\                   # 32 位系统核心文件，仅在 64 位 Windows 上存在
│   ├── WinSxS\                     # Windows 组件存储，管理不同版本的 DLL 以防止冲突
│   ├── Temp\                       # 系统临时文件，程序运行时的缓存文件
│   ├── Fonts\                      # 存放系统字体文件（如 Arial.ttf, SimSun.ttc）
│   ├── Resources\                  # 主题文件、界面资源（如壁纸、音效）
│   ├── Logs\                       # 系统日志文件
│   ├── INF\                        # 驱动安装信息文件
│   ├── Tasks\                      # 计划任务存储目录
│   ├── SoftwareDistribution\       # Windows 更新文件缓存
│   └── Web\                        # Edge 浏览器相关文件和壁纸存储
├── Users\                          # 用户目录，存放用户的个人数据
│   ├── Administrator\              # 管理员账户目录
│   ├── Default\                    # 默认用户配置模板，新建用户时会复制该目录
│   ├── Public\                     # 共享文件夹，所有用户可访问
│   ├── [用户名]\                    # 个人用户目录
│   │   ├── Desktop\                # 桌面文件
│   │   ├── Documents\              # 文档目录
│   │   ├── Downloads\              # 下载目录
│   │   ├── Pictures\               # 图片目录
│   │   ├── Videos\                 # 视频目录
│   │   ├── Music\                  # 音乐目录
│   │   ├── AppData\                # 应用程序数据（用户级）
│   │   │   ├── Local\              # 本地应用数据（如缓存文件）
│   │   │   ├── LocalLow\           # 低权限应用数据
│   │   │   └── Roaming\            # 可同步的用户数据（网络账户时可同步）
├── ProgramData\                    # 公共应用数据（类似 Linux 的 `/var` 目录）
├── PerfLogs\                       # 性能日志文件
├── Recovery\                       # 系统恢复文件
├── System Volume Information\      # 备份和恢复点信息（普通用户无法访问）
├── Recycle Bin\                    # 回收站，存放被删除但未永久清除的文件
└── Temp\                           # 系统级临时文件（可与 `C:\Windows\Temp` 不同）
```

## 查看信息

1. 查看系统详细信息：`systeminfo`

## 网络端口操作

1. 查看本机ip：`ipconfig`

## 其他操作

1. 开启WSL功能：管理员模式在`PowerShell`中运行`dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart`

## MobaXterm

**使用本机的conda**

[mobaXterm使用本机conda](https://www.cnblogs.com/AnonymousDestroyer/p/17258702.html)：在`~/.bashrc`中添加以下代码：

```bash
export PATH=/drives/d/app/anaconda/install/Scripts:$PATH
export PYTHONIOENCODING=utf-8
if [[ "${OSTYPE}" == 'cygwin' ]]; then
    set -o igncr
    export SHELLOPTS
fi
```

**tmux**

mobaxterm非常好地支持了鼠标左键选中复制，右键粘贴（需要勾选一下

但是在使用tmux的时候，鼠标的功能会遇到两难：
1. 如果需要用mobaxterm一模一样的”左键复制，右键粘贴“，那么就用不了tmux的鼠标，选中窗口切换等功能，就需要使用快捷键比较麻烦
2. 如果需要使用鼠标滚轮以及tmux直接鼠标切换窗口，那么就没办法”左键复制，右键粘贴“

那么根据我的习惯，最终采用比较能接受的方式，也就是上面的2

`~/.tmux.conf`配置如下：

```shell
# 编辑文件: vim  ~/.tmux.conf

set -g default-terminal "xterm-256color"

# 让tmux可以捕获鼠标活动
set -g mouse on
set -ga terminal-overrides ',xterm*:smcup@:rmcup@'

# 自定义状态栏显示内容
set -g status-left "Session: #S | Windows: #W"
set -g status-right "Time: %H:%M:%S | Date: %Y-%m-%d"

# 保留会话，关闭时不会销毁
set -g destroy-unattached off

# 激活配置: tmux source-file ~/.tmux.conf
```

这样的话就需要使用shift来配合鼠标的左右键了


# APPs

**Generals**

1. sinpaste：[https://zh.snipaste.com/](https://zh.snipaste.com/)
2. 飞书：[https://www.feishu.cn/download](https://www.feishu.cn/download)
3. vscode：[https://code.visualstudio.com/](https://code.visualstudio.com/)
4. cursor：[https://cursor.com/cn](https://cursor.com/cn)
5. todesk：[https://www.todesk.com/](https://www.todesk.com/)

**MacOS**

1. Mos：[https://mos.caldis.me/](https://mos.caldis.me/)（支持触控板跟鼠标都自然滚动）
2. AppCleaner：[https://freemacsoft.net/appcleaner/](https://freemacsoft.net/appcleaner/)（卸载清理软件）
3. iterm2：[https://iterm2.com/](https://iterm2.com/)
4. notepad--：[https://github.com/cxasm/notepad--](https://github.com/cxasm/notepad--)
5. keka：[https://www.keka.io/zh-cn/](https://www.keka.io/zh-cn/)（压缩与解压缩）

**Windows**

1. winrar：[https://www.rarlab.com/download.htm](https://www.rarlab.com/download.htm)
2. mobaxterm：[https://mobaxterm.mobatek.net/](https://mobaxterm.mobatek.net/)
3. notepad++：[https://notepad-plus-plus.org/downloads/](https://notepad-plus-plus.org/downloads/)