'''  风控岗打包所需文件  '''
from setuptools import setup, find_packages

# VERSION = "0.0.1" # 测试版本号默认0.0.1
# git tag -a v0.1.16b1 -m "version 0.1.16b1"
# git push origin --tags
VERSION = "0.1.20b3"

def filter_package():
    packages = []
    packages_all = find_packages()
    for i in packages_all:
        if i.split(".")[0] == 'ht_option_pricer':
            packages.append(i)
    return packages

# 手动读取 README.md 文件
try:
    with open('README.md', 'r', encoding='gbk') as f:  # 尝试使用 gbk 编码，可根据实际情况修改
        long_description = f.read()
except FileNotFoundError:
    long_description = ""

setup(name="ht_option_pricer",
      version=VERSION,
      author="HuataiGratWall",
      long_description=long_description,  # 使用读取的内容
      long_description_content_type='text/markdown',  # 指定内容类型
      description="huatai option pricing module for commodity and equity",
      author_email="caihongqing@htgwfzb.com",
      url='https://10.3.212.1:9002/pricer/ht_option_pricer/-/tree/main/ht_option_pricer',
      requires_python=">=3.6",
      packages=filter_package(),
      include_package_data=True,
      platforms="any",
      install_requires=['numpy', 'scipy', 'pandas']
      )

# user, pypi2023
# python -m build
# python -m twine upload ./dist/* --repository-url=http://10.3.212.1:9001 -u user -p pypi2023
# pip install ht_option_pricer --upgrade -i http://10.3.212.1:9001 --trusted-host 10.3.212.1
